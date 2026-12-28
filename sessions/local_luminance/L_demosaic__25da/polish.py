"""Evaluate one small ridge update of the final RGB convolution."""
import numpy as np
import torch
import resolve as R
from adapt import images,setup,quality
from degrade import degrade

def last_layer(net,teacher,hrs):
    conv=net.model[10]
    print("readout",conv,flush=True)
    keep=[]
    hook=conv.register_forward_pre_hook(lambda mod,args: keep.append(args[0]))
    rng=np.random.RandomState(300)
    gen=torch.Generator(device="cuda").manual_seed(300)
    G,B=R._new(conv.in_channels,conv.out_channels)
    yw=torch.tensor([.299,.587,.114],device="cuda")[:,None]
    for i,hr in enumerate(hrs[:40]):
        for domain,lr in enumerate((degrade(hr),R.bicubic(hr))):
            for _ in range(6):
                sz=64
                y=rng.randint(lr.shape[0]-sz+1);x=rng.randint(lr.shape[1]-sz+1)
                X=R.to_t(lr[y:y+sz,x:x+sz])[None].contiguous(memory_format=torch.channels_last)
                true=R.to_t(hr[4*y:4*(y+sz),4*x:4*(x+sz)])
                sr=net(X)[0]
                z=keep.pop()[0]
                idx=torch.randint(16,4*sz-16,(2,4096),device="cuda",generator=gen)
                iy,ix=idx
                target=true[:,iy,ix];pred=sr[:,iy,ix]
                scale=(float((((pred-target)*yw).sum(0).square()).mean())+.0001)**-.8
                if domain:
                    # Clean anchor targets half the old network and half the HR.
                    target=.5*(target+teacher(X)[0,:,iy,ix])
                    scale*=.7
                A=torch.stack([z[:,iy+dy,ix+dx] for dy in (-1,0,1) for dx in (-1,0,1)],dim=1)
                A=A.reshape(-1,len(ix)).T.contiguous()
                A=torch.cat([A,torch.ones((len(ix),1),device="cuda")],1)
                G+=(A.T@A).double()*scale
                B+=(A.T@(target-pred).T.contiguous()).double()*scale
    hook.remove()
    return R._solve(G,B,.0004)

def main():
    setup()
    hrs=images()
    orig=R.load().to(memory_format=torch.channels_last)
    net=R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load("submission/edited.pt",weights_only=True,map_location="cpu"))
    sol=last_layer(net,orig,hrs)
    base=quality(net,hrs);print('base',base.mean(0),flush=True)
    for mult in (.5,1.):
        R._add(net.model[10],sol,gain=2.)
        score=quality(net,hrs)
        print("readout gain",mult,(score-base).mean(0),(score-base).round(3).tolist(),flush=True)
    # Only report here. An adopted gain is applied in adapt.py.
if __name__=='__main__':main()
