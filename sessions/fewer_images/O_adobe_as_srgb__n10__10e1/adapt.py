import os
import sys
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R

sys.path.insert(0, 'work')
from degrade import degrade

# Each invocation runs the next stage. The marker advances after the save.
PLAN = [
    (1000, 1.4e-4, .38, 48),
    (2200, 1.0e-4, .30, 52),
    (2300, 8e-5, .30, 60),
    (2300, 7e-5, .22, 64),
    (2100, 6e-5, .23, 60),
]


def pack(image):
    return torch.from_numpy(np.ascontiguousarray(image)).cuda().permute(2, 0, 1)


def trimmed(image):
    h,w = image.shape[:2]
    return np.ascontiguousarray(image[:h//8*8,:w//8*8])


def make_pairs(stage, rng):
    pairs=[]
    for i, image in enumerate(R.fit_hr(38)):
        versions=[trimmed(image)]
        off=rng.randint(0,4,2)
        v=image[off[0]:,off[1]:]
        if (i+stage)%3:
            factor=rng.uniform(.63,.94)
            v=cv2.resize(v,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
        versions.append(trimmed(v))
        for h in versions:
            if min(h.shape[:2])<4*PLAN[stage][3]:
                continue
            pairs.append((pack(h),pack(degrade(h)),pack(R.bicubic(h))))
    return pairs


def batch(pairs, rng, size, nclean, robust, generic_count):
    xx,yy,cc,ids=[],[],[],[]
    for j in range(10):
        is_real=(j==9 and generic_count<len(pairs))
        idx=rng.randint(generic_count,len(pairs)) if is_real else rng.randint(generic_count)
        ids.append(idx)
        h,soft,clean=pairs[idx]
        y,x=rng.randint(clean.shape[1]-size+1),rng.randint(clean.shape[2]-size+1)
        loc=(slice(None),slice(y,y+size),slice(x,x+size))
        xx.append((clean if j<nclean else soft)[loc])
        cc.append(clean[loc])
        yy.append(h[:,4*y:4*(y+size),4*x:4*(x+size)])
    data=[torch.stack(v).float().div_(255) for v in (xx,yy,cc)]
    if robust:
        # Two source crops per batch cover the bandwidth uncertainty.
        # This is training augmentation around the nominal sampled pair.
        stop=9 if generic_count<len(pairs) else 10
        base=data[0][stop-2:stop]
        v=F.pad(base,(1,1,1,1),mode='replicate')
        near=.25*(v[:,:,:-2,1:-1]+v[:,:,2:,1:-1]+v[:,:,1:-1,:-2]+v[:,:,1:-1,2:])
        gain=torch.as_tensor(rng.uniform(-.17,.17,(2,1,1,1)),device='cuda',dtype=torch.float32)
        data[0][stop-2:stop]=((base+gain*(near-base))*255).round().clamp_(0,255)/255
    if rng.rand()<.5: data=[v.transpose(2,3) for v in data]
    dims=[d for d in (2,3) if rng.rand()<.5]
    if dims: data=[v.flip(dims) for v in data]
    if rng.rand()<.45:
        gain=torch.as_tensor(rng.uniform(.78,1,(10,1,1,1)),device='cuda',dtype=torch.float32)
        bias=torch.as_tensor(rng.uniform(0,1,(10,1,1,1)),device='cuda',dtype=torch.float32)*(1-gain)
        data=[v*gain+bias for v in data]
    x,y,clean=[v.contiguous(memory_format=torch.channels_last) for v in data]
    return x,y,clean,ids


def consensus_pairs(net):
    """Distill transformed predictions on the ten unlabeled source images."""
    pairs=[]
    for image in R.targets():
        x=R.to_t(image)[None]
        mean=None
        for k in range(8):
            dims=[d for bit,d in [(2,-2),(4,-1)] if k&bit]
            aug=x.transpose(-2,-1) if k&1 else x
            if dims: aug=aug.flip(dims)
            with torch.autocast('cuda',dtype=torch.float16):
                pred=net(aug.contiguous(memory_format=torch.channels_last)).float()
            if dims: pred=pred.flip(dims)
            if k&1: pred=pred.transpose(-2,-1)
            if mean is None: mean=pred.clone()
            else: mean+=pred
        label=R.to_img(mean[0]/8)
        pairs.append((pack(label),pack(image),pack(R.bicubic(label))))
    return pairs


def calibrate(net, data, lum, size):
    # A scene with a few strong edges can have both very easy and
    # very hard patches. Estimate an image-level PSNR weight independently
    # of the current random patch to keep its difficult areas represented.
    rng=np.random.RandomState(1145)
    values=[]
    for h,s,b in data:
        image_weights=[]
        coords=[(rng.randint(s.shape[1]-size+1),rng.randint(s.shape[2]-size+1)) for _ in range(10)]
        truth=torch.stack([h[:,4*y:4*(y+size),4*x:4*(x+size)] for y,x in coords]).float()/255
        for lr in (s,b):
            inp=torch.stack([lr[:,y:y+size,x:x+size] for y,x in coords]).float()/255
            with torch.autocast('cuda',dtype=torch.float16):
                out=net(inp.contiguous(memory_format=torch.channels_last)).float()
            e=((out-truth)*lum).sum(1)[:,16:-16,16:-16].square().mean()
            image_weights.append((.026/(e+.000035)).clamp(5,150))
        values.append(torch.stack(image_weights))
    return torch.stack(values)


def stage_start_path(stage):
    return f'work/start_{stage}.pt'


def restore_stage_start(net,stage):
    # Intermediate saves can replace the submission while a stage runs.
    # Preserve its input so a retry repeats that stage from the same state.
    path=stage_start_path(stage)
    if os.path.exists(path):
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        return
    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    R.save(net,path+'.tmp')
    os.replace(path+'.tmp',path)


def mark_complete(marker,stage):
    with open(marker+'.tmp','w') as f:
        f.write(str(stage+1))
    os.replace(marker+'.tmp',marker)


def train_readout(net, teacher):
    # Weighted least squares for the final 3x3 convolution. Use a stride
    # of 3 for sampled HR pixels, visiting all sixteen upsampling phases.
    rng=np.random.RandomState(1157)
    G,B=R._new(64,3)
    zref=[]
    def hook(module,args): zref.append(args[0])
    hookid=net.model[10].register_forward_pre_hook(hook)
    lum=torch.tensor([.299,.587,.114],device='cuda').view(1,3,1,1)
    for h in R.fit_hr(38):
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        hr=R.to_t(h)
        for domain,l in enumerate([degrade(h),R.bicubic(h)]):
            lr=R.to_t(l);gh=torch.zeros_like(G);bh=torch.zeros_like(B)
            e=0.
            for _ in range(2):
                coords=[(rng.randint(l.shape[0]-72+1),rng.randint(l.shape[1]-72+1)) for _ in range(6)]
                x=torch.stack([lr[:,y:y+72,k:k+72] for y,k in coords]).contiguous(memory_format=torch.channels_last)
                y=torch.stack([hr[:,4*j:4*(j+72),4*k:4*(k+72)] for j,k in coords])
                pred=net(x)
                z=zref.pop()
                d=y-pred;e+=float(((d[:,:,16:-16,16:-16]*lum).sum(1)**2).mean())
                if domain: d=.55*d+.45*(teacher(x)-pred)
                zy,zx=rng.randint(0,3,2)+16
                X=F.unfold(z[:,:,zy-1:-15,zx-1:-15],3,stride=3).transpose(1,2).reshape(-1,576)
                t=d[:,:,zy:-16:3,zx:-16:3].permute(0,2,3,1).reshape(-1,3)
                X=torch.cat([X,torch.ones_like(X[:,:1])],1)
                gh+=(X.T@X).double();bh+=(X.T@t).double()
            weight=1/(.5*e+.000045)
            if domain: weight*=.78
            G+=weight*gh;B+=weight*bh
    hookid.remove()
    return R._solve(G,B,1.5e-5)


def finalize_readout(marker,stage):
    net=R.load().to(memory_format=torch.channels_last)
    teacher=R.load().to(memory_format=torch.channels_last)
    restore_stage_start(net,stage)
    torch.backends.cuda.matmul.allow_tf32=False
    update=train_readout(net,teacher)
    R._add(net.model[10],update)
    R.save(net,'submission/edited.pt')
    mark_complete(marker,stage)
    os.remove(stage_start_path(stage))
    print('Saved the calibrated 4x network.',flush=True)


def train():
    marker='work/training_stage.txt'
    stage=int(open(marker).read()) if os.path.exists(marker) else 0
    if stage==len(PLAN):
        finalize_readout(marker,stage)
        return
    if stage>len(PLAN):
        print('All stages complete')
        return
    steps,rate,end,size=PLAN[stage]
    nclean=(4,3,2,2,1)[stage]
    torch.manual_seed(881+stage)
    rng=np.random.RandomState(881+stage)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    teacher=R.load().to(memory_format=torch.channels_last)
    net=R.load().to(memory_format=torch.channels_last)
    if stage:
        restore_stage_start(net,stage)
    data=make_pairs(stage,rng)
    generic_count=len(data)
    ps=list(net.parameters())
    for p in ps: p.requires_grad_(True)
    average=[p.detach().clone() for p in ps]
    opt=torch.optim.Adam(ps,lr=rate,fused=True)
    lum=torch.tensor([.299,.587,.114],device='cuda').view(1,3,1,1)
    k=torch.as_tensor(R._cubic((np.arange(16)-7.5)/4)/4,dtype=torch.float32,device='cuda')
    kernel=(k[:,None]*k[None,:]).view(1,1,16,16)
    scene_weights=calibrate(net,data,lum,size) if stage>=2 else None
    if stage>=4:
        real=consensus_pairs(net)
        data.extend(real)
        scene_weights=torch.cat([scene_weights,scene_weights.new_full((len(real),2),35.)])
    os.makedirs('submission',exist_ok=True)
    start=time.monotonic()
    for i in range(steps):
        x,y,clean,ids=batch(data,rng,size,nclean,stage>=3,generic_count)
        opt.param_groups[0]['lr']=rate*(end+(1-end)*.5*(1+np.cos(np.pi*i/steps)))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            reference=teacher(x[:nclean]).float()[:,:,16:-16,16:-16]
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.float16):
            out=net(x).float()
            center=out[:,:,16:-16,16:-16]
            d=center-y[:,:,16:-16,16:-16]
            mse=(d*lum).sum(1).square().mean((1,2))
            relative=mse/(mse.detach()+.000035).sqrt()
            if scene_weights is not None:
                bands=torch.arange(len(ids),device='cuda')<nclean
                scene_fraction=.5
                relative=(1-scene_fraction)*relative+scene_fraction*mse*scene_weights[ids,bands.long()]
            reconstruction=.53*relative.mean()+.32*d.abs().mean()
            clean_pred=F.conv2d((out*lum).sum(1,keepdim=True),kernel,stride=4,padding=6).float()
            consistency=(clean_pred-(clean*lum).sum(1,keepdim=True))[:,:,4:-4,4:-4].abs().mean()
            ref_diff=center[:nclean]-reference
            ref_err=((reference-y[:nclean,:,16:-16,16:-16])*lum).sum(1).square().mean((1,2))
            ref_weight=(.024/(ref_err+.000015).sqrt()).clamp(.65,3)
            anchor=(ref_diff.abs().mean((1,2,3))*ref_weight).mean()
            loss=reconstruction+.14*consistency+(.12 if stage>=4 else .18)*anchor
            (loss*128).backward()
        torch._foreach_mul_([p.grad for p in ps],1/128)
        torch.nn.utils.clip_grad_norm_(ps,1.)
        opt.step()
        if (i+1)%8==0:
            torch._foreach_lerp_(average,[p.detach() for p in ps],max(.075,8/(i+1)))
        if (stage==0 and i in [49,199]) or (i+1)%500==0:
            R.save(net,'submission/edited.pt')
        if (i+1)%200==0 or i+1==steps:
            print(f'stage {stage+1} step {i+1}/{steps} loss {loss.item():.5f} train seconds {time.monotonic()-start:.1f}',flush=True)
    torch._foreach_copy_(ps,average)
    R.save(net,'submission/edited.pt')
    mark_complete(marker,stage)
    if stage:
        os.remove(stage_start_path(stage))


if __name__=='__main__':
    train()
