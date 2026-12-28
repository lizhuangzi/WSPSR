"""Source adaptation by real-input restoration distillation and bicubic rehearsal."""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import resolve as R

SAVE = "submission/edited.pt"
STEPS = 800
SEED = 491
TARGET_TRAIN = [i for i in range(20) if i % 5 != 3]
GAIN = 0.17


def sharpen_observation(a):
    # Detail prior on an observed source LR image. Preserves constant colours.
    v = F.pad(a[None], (1, 1, 1, 1), mode="replicate")[0]
    lap = 4*a - v[:, :-2, 1:-1] - v[:, 2:, 1:-1] - v[:, 1:-1, :-2] - v[:, 1:-1, 2:]
    lo = -F.max_pool2d(-a, 5, 1, 2)
    hi = F.max_pool2d(a, 5, 1, 2)
    strong = ((hi - lo - .06) / .18).clamp(0, 1)
    hi = hi.lerp(F.max_pool2d(a, 3, 1, 1), strong)
    lo = lo.lerp(-F.max_pool2d(-a, 3, 1, 1), strong)
    slack = .002 + .01 * (hi - lo)
    return (a + GAIN * lap).clamp(min=lo-slack, max=hi+slack).clamp(0, 1)


def tiled(net, x):
    _, h, w = x.shape
    out = torch.empty(3, 4*h, 4*w, device=x.device, dtype=torch.float16)
    for i in range(0, h, 176):
        for j in range(0, w, 176):
            y, z = max(i-24, 0), max(j-24, 0)
            bottom, right = min(i+176,h), min(j+176,w)
            patch = x[:, y:bottom+24, z:right+24]
            a = net(patch[None])[0]
            out[:, i*4:bottom*4, j*4:right*4] = a[:, (i-y)*4:(bottom-y)*4, (j-z)*4:(right-z)*4]
    return out


def sample(xs, ys, indices, n, rng, p=48, with_indices=False):
    a,b = [],[]
    chosen=rng.choice(indices,n)
    for k in chosen:
        l,h = xs[k],ys[k]
        top = rng.randint(l.shape[1]-p+1)
        left = rng.randint(l.shape[2]-p+1)
        u,v = l[:,top:top+p,left:left+p],h[:,4*top:4*(top+p),4*left:4*(left+p)]
        if rng.rand()<.5: u,v=u.flip([2]),v.flip([2])
        if rng.rand()<.5: u,v=u.flip([1]),v.flip([1])
        if rng.rand()<.5: u,v=u.transpose(1,2),v.transpose(1,2)
        a.append(u)
        b.append(v)
    pair=torch.stack(a).float(),torch.stack(b).float()
    return (*pair,chosen.tolist()) if with_indices else pair


def luma(x):
    return .299*x[...,0,:,:]+.587*x[...,1,:,:]+.114*x[...,2,:,:]


def detail(x):
    y=luma(x.float().clamp(0,1))
    h,w=y.shape
    win=torch.hann_window(h,device=y.device)[:,None]*torch.hann_window(w,device=y.device)[None,:]
    power=torch.fft.rfft2((y-y.mean())*win).abs().square()
    fy=torch.fft.fftfreq(h,device=y.device)[:,None]*4
    fx=torch.fft.rfftfreq(w,device=y.device)[None,:]*4
    r=(fx.square()+fy.square()).sqrt()
    band=lambda lo,hi: power[(r>=lo)&(r<hi)].mean().clamp_min(1e-12).log10()
    return float(band(.32,.50)-band(.04,.12))


def windows(x):
    h,w=x.shape[-2:]
    p=min(112,h,w)
    return [(int(f*(h-p)),int(g*(w-p)),p) for f,g in ((.24,.68),(.73,.32))]


def probes(net, xs, refs):
    rows=[]
    for x,ref in zip(xs,refs):
        for y,z,p in windows(x):
            inp=x[:,y:y+p,z:z+p]
            pred=net(inp[None])[0]
            crop=lambda a:a[:,16:-16,16:-16]
            q=crop(pred)
            r=crop(ref[:,4*y:4*(y+p),4*z:4*(z+p)].float())
            rows.append((R.psnr_y(q,r),detail(q),detail(r),float((luma(q)-luma(r)).mean())*255))
    return np.array(rows).reshape(len(xs),2,4).mean(1)


def print_check(label, t, g, t0, g0):
    dt=t-t0
    dg=g[:,0]-g0[:,0]
    print(label,'generic mean, min and per-image delta',round(dg.mean(),3),round(dg.min(),3),dg.round(2),flush=True)
    hold=[i for i in range(20) if i not in TARGET_TRAIN]
    print(label,'target log power before/after/guide',np.round([t0[:,1].mean(),t[:,1].mean(),t[:,2].mean()],3),
          'proxy Y dB delta all/held',np.round([dt[:,0].mean(),dt[hold,0].mean()],2),
          'mean absolute per-image Y bias vs guide',round(np.abs(t[:,3]).mean(),3),flush=True)


def main():
    torch.manual_seed(SEED)
    rng=np.random.RandomState(SEED)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    Path('submission').mkdir(exist_ok=True)
    teacher=R.load()
    net=R.load()
    imgs=R.fit_hr()
    gx=[R.to_t(R.bicubic(h)) for h in imgs]
    gh=[R.to_t(h).half() for h in imgs]
    tx=[R.to_t(x) for x in R.targets()]
    guide=[tiled(teacher,sharpen_observation(x)).clamp_(0,1) for x in tx]
    # Combine ordinary ground truth and original predictions in the training reference.
    gy=[(.65*tiled(teacher,x).clamp_(0,1)+.35*h) for x,h in zip(gx[:30],gh)]
    g0=probes(teacher,gx[30:40],gh[30:40])
    t0=probes(teacher,tx,guide)
    print('cached references',flush=True)

    # Pilot: can a single linear HR readout support both domains?
    G,B=R._new(64,3)
    zs=[]
    hook=net.model[10].register_forward_pre_hook(lambda mod,args:zs.append(args[0]))
    for k in range(60):
        xs,ys,ids=(tx,guide,TARGET_TRAIN) if k%3 else (gx,gy,range(30))
        x,y=sample(xs,ys,ids,1,rng,56)
        pred=net(x)
        # Ignore crop and HR readout boundaries using a zero residual there.
        resid=y-pred
        resid[:,:,:12]=0
        resid[:,:,-12:]=0
        resid[:,:,:,:12]=0
        resid[:,:,:,-12:]=0
        R._gram(G,B,zs.pop(),resid[0])
    hook.remove()
    R._add(net.model[10],R._solve(G,B,.00015))
    pt,pg=probes(net,tx,guide),probes(net,gx[30:40],gh[30:40])
    print_check('readout',pt,pg,t0,g0)
    best=-float('inf')
    if (pg[:,0]-g0[:,0]).mean()>-.75:
        R.save(net,SAVE)
        best=(pt[[3,8,13,18],0]-t0[[3,8,13,18],0]).mean()
    else:
        net.load_state_dict(teacher.state_dict())
        R.save(net,SAVE)
        best=0.
    # Train within the original network. The last trunk convolution and
    # reconstruction layers can use the frozen RRDBs' spatial context.
    head=[net.model[1].sub[23],net.model[3],net.model[6],net.model[8],net.model[10]]
    ps=[p for m in head for p in m.parameters()]
    for p in ps: p.requires_grad_(True)
    opt=torch.optim.Adam(ps,lr=1e-4)
    for step in range(1,STEPS+1):
        lr=1e-4*(.12+.88*(1+math.cos(math.pi*(step-1)/STEPS))/2)
        opt.param_groups[0]['lr']=lr
        a,b=sample(tx,guide,TARGET_TRAIN,6,rng)
        c,d=sample(gx,gy,range(30),4,rng)
        x,y=torch.cat([a,c]),torch.cat([b,d])
        with torch.enable_grad():
            resid=(net(x)-y)[:,:,12:-12,12:-12]
            # Smooth L1 for stability, plus a luminance term for the scoring channel.
            loss=(resid.square()+.003**2).sqrt().mean()+.6*(luma(resid).square()+.003**2).sqrt().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps,1.)
        opt.step()
        if step in (200,STEPS):
            pt,pg=probes(net,tx,guide),probes(net,gx[30:40],gh[30:40])
            print_check(f'step{step}',pt,pg,t0,g0)
            score=(pt[[3,8,13,18],0]-t0[[3,8,13,18],0]).mean()
            delta=pg[:,0]-g0[:,0]
            if score>best and delta.mean()>-.75 and np.percentile(delta,20)>-1.1:
                R.save(net,SAVE)
                best=score
                print('saved step',step,flush=True)
        elif step%100==0: print('step',step,'loss',round(loss.item(),5),flush=True)

    # The first mixed fit still cost some high-PSNR ordinary images over a dB.
    # Normalize the ordinary squared error by the frozen model's image difficulty.
    net.load_state_dict(torch.load(SAVE,map_location='cuda',weights_only=True))
    def selection(t,g):
        gain=(t[[3,8,13,18],0]-t0[[3,8,13,18],0]).mean()
        delta=g[:,0]-g0[:,0]
        return gain+3*delta.mean()+.7*np.percentile(delta,10)
    best_value=selection(probes(net,tx,guide),probes(net,gx[30:40],gh[30:40]))
    difficulty=[]
    for label,truth in zip(gy,gh):
        d=luma((label.float()-truth.float())/.65)[8:-8,8:-8]
        difficulty.append(d.square().mean())
    scale=torch.stack(difficulty)+.010**2
    deeper=[p for i in range(17,23) for p in net.model[1].sub[i].parameters()]
    for p in deeper: p.requires_grad_(True)
    opt=torch.optim.Adam([dict(params=ps,lr=4e-5),dict(params=deeper,lr=1.5e-5)])
    n_refine=1600
    for step in range(1,n_refine+1):
        rate=.08+.92*(1+math.cos(math.pi*(step-1)/n_refine))/2
        opt.param_groups[0]['lr']=4e-5*rate
        opt.param_groups[1]['lr']=1.5e-5*rate
        a,b=sample(tx,guide,TARGET_TRAIN,6,rng,64)
        c,d,ids=sample(gx,gy,range(30),4,rng,64,with_indices=True)
        x=torch.cat([a,c])
        y=torch.cat([b,d])
        with torch.enable_grad():
            err=(net(x)-y)[:,:,16:-16,16:-16]
            lum=luma(err)
            pix=(err.square()+.002**2).sqrt().mean()+.6*(lum.square()+.002**2).sqrt().mean()
            gerr=lum[6:].square().mean((1,2))+.25*err[6:].square().mean((1,2,3))
            loss=pix+.012*(gerr/scale[ids]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps+deeper,1.)
        opt.step()
        if step in (400,900,n_refine):
            pt,pg=probes(net,tx,guide),probes(net,gx[30:40],gh[30:40])
            print_check(f'refine{step}',pt,pg,t0,g0)
            score=selection(pt,pg)
            if score>best_value and (pg[:,0]-g0[:,0]).mean()>-.75:
                R.save(net,SAVE)
                best_value=score
                print('saved refinement',step,flush=True)
        elif step%200==0: print('refinement',step,'loss',round(loss.item(),5),flush=True)


    # Validate the exact saved state on full images with disjoint final indices.
    net.load_state_dict(torch.load(SAVE,map_location='cuda',weights_only=True),strict=True)
    pt=probes(net,tx,guide)
    print('target proxy per-image PSNR change',np.round(pt[:,0]-t0[:,0],2),flush=True)
    # Pool full native-resolution target predictions as a separate check.
    # Standard bicubic provides a common analysis scale for all three outputs.
    whole_proxy,drift=[],[]
    outputs=[[],[],[]]
    for x,r in zip(tx,guide):
        orig=tiled(teacher,x).float()
        edit=tiled(net,x).float()
        whole_proxy.append((R.psnr_y(orig,r.float()),R.psnr_y(edit,r.float())))
        drift.append(float(luma(edit.clamp(0,1)-orig.clamp(0,1)).mean())*255)
        for pool,sr in zip(outputs,[orig,edit,r]):
            pool.append(R.bicubic(R.to_img(sr.float())))
    print('full target proxy baseline/edited mean',np.mean(whole_proxy,0).round(3),
          'per-image change',np.diff(whole_proxy,axis=1).flatten().round(2),flush=True)
    print('target full absolute mean luminance change mean/max',np.round([np.mean(np.abs(drift)),np.max(np.abs(drift))],3),flush=True)
    for name,images in zip(('original projected','edited projected','guide projected'),outputs):
        profile=R.profile(images)
        print(name,[round(profile['lum_spectrum_'+str(i)].mean(),3) for i in range(1,7)],flush=True)


    base,edit=[],[]
    for i,x in enumerate(gx[30:],30):
        h=R.to_t(imgs[i])
        base.append(R.psnr_y(tiled(teacher,x).float(),h.float()))
        edit.append(R.psnr_y(tiled(net,x).float(),h.float()))
    diff=np.array(edit)-base
    print('whole ordinary base',np.round(base,2),'edited',np.round(edit,2),flush=True)
    print('whole ordinary base/edited mean',np.mean(base),np.mean(edit),flush=True)
    print('whole ordinary delta',diff.round(3),'mean',diff.mean(),'final ten',diff[10:].mean(),flush=True)

if __name__=='__main__':
    main()
