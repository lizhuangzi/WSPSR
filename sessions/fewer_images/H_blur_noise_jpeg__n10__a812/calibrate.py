"""Fit and validate a small luminance correction to the existing output convolution."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from adapt import additional_views, prepare, tensor, validation


def readout_fit(net, pairs, seed=642):
    rng=np.random.RandomState(seed)
    tail=net.model[10]
    c=tail.in_channels
    n=9*c+1
    gram=torch.zeros(n,n,device="cuda",dtype=torch.float64)
    rhs=torch.zeros(n,1,device="cuda",dtype=torch.float64)
    feature=[]
    handle=tail.register_forward_pre_hook(lambda module,args: feature.append(args[0]))
    w=torch.tensor([.299,.587,.114],device="cuda")[None,:,None,None]
    teacher=R.load()
    for hr,source,clean in pairs:
        for idx,lr in enumerate((source,clean)):
            features=[]
            residuals=[]
            errors=[]
            size=40
            for batch in range(2):
                xs,ys=[],[]
                for _ in range(8):
                    y=rng.randint(lr.shape[0]-size+1)
                    x=rng.randint(lr.shape[1]-size+1)
                    xs.append(R.to_t(lr[y:y+size,x:x+size]))
                    ys.append(R.to_t(hr[4*y:4*(y+size),4*x:4*(x+size)]))
                x,y=torch.stack(xs),torch.stack(ys)
                sr=net(x)
                z=feature.pop()
                offset_y,offset_x=rng.randint(4,size=2)
                sy,sx=9+offset_y,9+offset_x
                z=F.unfold(z[:,:,sy-1:-8,sx-1:-8],3,stride=4)
                design=z.transpose(1,2).reshape(-1,n-1)
                delta=((y-sr)*w).sum(1)
                errors.append(delta[:,8:-8,8:-8].square().mean())
                if idx:
                    delta=.4*delta+.6*((teacher(x)-sr)*w).sum(1)
                res=delta[:,sy:-9:4,sx:-9:4].reshape(-1,1)
                assert len(design)==len(res)
                features.append(design)
                residuals.append(res)
            design=torch.cat(features)
            design=torch.cat([design,torch.ones(len(design),1,device="cuda")],1)
            target=torch.cat(residuals)
            weight=(.75 if idx==0 else .25)/torch.stack(errors).mean().clamp_min(.00016)
            gram+=(design.T@design).double()*weight/len(design)
            rhs+=(design.T@target).double()*weight/len(design)
    handle.remove()
    return R._solve(gram,rhs,.002)


def calibrate(net,pairs):
    pre=validation(net,pairs[40:])
    sol=readout_fit(net,pairs[:40]+additional_views(pairs[:40],642))
    correction=sol.expand(-1,3).contiguous()
    R._add(net.model[10],correction*.65)
    post=validation(net,pairs[40:])
    delta=(post-pre).mean(0)
    print("readout changes",np.round(post-pre,4).tolist(),"mean",delta,flush=True)
    if delta[0]<.008 or delta[1]<-.10:
        R._add(net.model[10],-correction*.65)
        return False
    return True


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net=R.load()
    net.load_state_dict(torch.load("submission/edited.pt",map_location="cuda",weights_only=True))
    if calibrate(net,prepare()):
        R.save(net,"submission/edited.pt")
        print("Applied readout correction.",flush=True)
