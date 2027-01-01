"""Run once per stage from the case root. The fourth stage also calibrates the readout."""
from pathlib import Path
import math
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import resolve as R
from degrade import degrade


def prepare():
    images = [np.ascontiguousarray(h[:h.shape[0]//8*8, :h.shape[1]//8*8]) for h in R.fit_hr()]
    return [(h, degrade(h), R.bicubic(h)) for h in images]


def additional_views(pairs,seed):
    rng=np.random.RandomState(seed)
    views=[]
    for hr,_,_ in pairs:
        # Rotate the scene before applying the fixed directional source model.
        h=np.rot90(hr,rng.randint(4))
        if rng.randint(2):
            h=h[:,::-1]
        h=h[rng.randint(32):,rng.randint(32):]
        if rng.rand()<.4:
            s=rng.uniform(.7,.95)
            h=cv2.resize(h,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        lut=np.rint(255*(np.arange(256)/255)**rng.uniform(.85,1.4)).astype(np.uint8)
        h=cv2.LUT(h,lut)
        views.append((h,degrade(h),R.bicubic(h)))
    return views


def tensor(image):
    return torch.as_tensor(np.ascontiguousarray(image),device="cuda").permute(2,0,1)


def crop_data(pairs, size, rng, batch, clean_count):
    xs, ys, indices = [], [], []
    for j in range(batch):
        index=rng.randint(len(pairs))
        hr, source, clean = pairs[index]
        indices.append(index)
        lr = clean if j < clean_count else source
        h, w = lr.shape[1:]
        y, x = rng.randint(h-size+1), rng.randint(w-size+1)
        xs.append(lr[:,y:y+size,x:x+size])
        ys.append(hr[:,4*y:4*(y+size),4*x:4*(x+size)])
    xs,ys = torch.stack(xs), torch.stack(ys)
    for axis in (2,3):
        if rng.randint(2):
            xs,ys = xs.flip((axis,)),ys.flip((axis,))
    return xs.float()/255, ys.float()/255, indices


def validation(net, held):
    scores = []
    # Evaluate the same two regions of every held-out scene at each checkpoint.
    for hr, source, clean in held:
        h,w = source.shape[:2]
        p = min(h,w,128)
        boxes = [((h-p)//4,(w-p)//4), (3*(h-p)//4,3*(w-p)//4)]
        per_image = []
        for y,x in boxes:
            ref=R.to_t(hr[4*y:4*(y+p),4*x:4*(x+p)])
            pair=torch.stack([R.to_t(lr[y:y+p,x:x+p]) for lr in (source,clean)])
            out=net(pair)
            per_image.append([R.psnr_y(item,ref,border=16) for item in out])
        scores.append(np.mean(per_image,axis=0))
    return np.array(scores)


def fit(net, pairs, steps, lr, seed, size=40, batch=10, clean_count=3, scene_weighted=False, source_share=.70):
    data=[tuple(tensor(img) for img in row) for row in pairs]
    params=list(net.parameters())
    for p in params:
        p.requires_grad_(True)
    rng=np.random.RandomState(seed)
    opt=torch.optim.Adam(params,lr=lr, fused=True)
    ema=[p.detach().clone() for p in params]
    lum=torch.tensor([.299,.587,.114],device="cuda").view(1,3,1,1)
    start=time.time()
    teacher=R.load()
    scene_mse=torch.full((len(pairs),),.0025,device="cuda")
    for it in range(steps):
        x,y,indices=crop_data(data,size,rng,batch,clean_count)
        teacher_y=teacher(x[:clean_count])[:,:,12:-12,12:-12]
        opt.param_groups[0]["lr"]=lr*(.12+.88*.5*(1+math.cos(math.pi*it/steps)))
        with torch.enable_grad():
            pred=net(x)[:,:,12:-12,12:-12]
            error=pred-y[:,:,12:-12,12:-12]
            luma=(error*lum).sum(1)
            # Per-patch normalization balances detailed and smooth scenes for mean PSNR.
            mse=luma.square().mean((1,2))
            patch_loss=(.4*error.abs().mean((1,2,3))+.25*luma.abs().mean((1,2)) +
                        .35*(mse+1e-5).sqrt())
            source_loss=patch_loss[clean_count:].mean()
            if scene_weighted:
                ids=torch.tensor(indices[clean_count:],device="cuda")
                ref=scene_mse[ids].clamp_min(.00012)
                relative_mse=(mse[clean_count:]/ref).mean()
                source_loss=.48*source_loss+.52*.022*relative_mse
            anchor=(pred[:clean_count]-teacher_y).abs().mean()
            if source_share==.70:
                loss=.70*source_loss+.12*patch_loss[:clean_count].mean()+.18*anchor
            else:
                clean_loss=.4*patch_loss[:clean_count].mean()+.6*anchor
                loss=source_share*source_loss+(1-source_share)*clean_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1)
        opt.step()
        if scene_weighted:
            # Each draw updates the scene's expected distortion, including duplicate draws.
            delta=.035*(mse[clean_count:].detach()-scene_mse[ids])
            scene_mse.index_add_(0,ids,delta)
        torch._foreach_lerp_(ema,[p.detach() for p in params],max(.025,1/(it+1)))
        if (it+1)%100==0:
            print("step",it+1,"loss",round(float(loss),5),"seconds",round(time.time()-start,1),flush=True)
        if (it+1)==100 and not Path("submission/edited.pt").exists():
            R.save(net,"submission/edited.pt")
    for p,e in zip(params,ema):
        p.copy_(e)
        p.requires_grad_(False)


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


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    marker=Path("work/final_stage.txt")
    phase=int(marker.read_text()) if marker.exists() else 0
    stages=[(2400,1.2e-4,207), (2400,8e-5,326,48), (2400,5e-5,824,48),
            (1800,4e-5,964,64,10,2)]
    if phase>=len(stages):
        print("All training stages complete.")
        return
    default_cudnn=torch.backends.cudnn.allow_tf32
    default_matmul=torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    net=R.load()
    pairs=prepare()
    held=pairs[40:]
    if phase==0:
        original=validation(net,held)
        np.save("work/baseline.npy",original)
    else:
        original=np.load("work/baseline.npy")
        net.load_state_dict(torch.load("submission/edited.pt",map_location="cuda",weights_only=True))
    train=pairs[:40]
    if phase>0:
        train=train+additional_views(train,stages[phase][2])
        R.save(net,"work/prior.pt")
    previous=validation(net,held) if phase>=3 else None
    fit(net,train,*stages[phase],scene_weighted=phase>=2,source_share=.83 if phase>=3 else .70)
    scores=validation(net,held)
    print("base",original.round(3).tolist(), "scores",scores.round(3).tolist(),flush=True)
    print("mean/delta",scores.mean(0), (scores-original).mean(0),flush=True)
    keep=True
    if previous is not None:
        keep=(scores[:,0]-previous[:,0]).mean()>.005 and (scores[:,1]-original[:,1]).mean()>-.65
    if keep:
        R.save(net,"submission/edited.pt")
    print("Accepted checkpoint",bool(keep),flush=True)
    if phase==len(stages)-1:
        torch.backends.cudnn.allow_tf32=default_cudnn
        torch.backends.cuda.matmul.allow_tf32=default_matmul
        net.load_state_dict(torch.load("submission/edited.pt",map_location="cuda",weights_only=True))
        if calibrate(net,pairs):
            R.save(net,"submission/edited.pt")
    marker.write_text(str(phase+1))


if __name__=="__main__":
    run()
