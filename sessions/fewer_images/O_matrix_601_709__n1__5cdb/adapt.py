"""Fit and verify the edited RRDB network in the task GPU case."""
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import resolve as R
from degrade import degrade


def byte_tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to('cuda').permute(2, 0, 1)


def source_view(hr, index, variant, stage):
    if stage < 2:
        return degrade(hr)
    period=24 if stage>=3 else 16
    slot=(5*index+3*variant+stage)%period-(period-16)
    if slot < 8:
        return degrade(hr)
    # Endpoints of the fitted footprint and nearby blur strengths test uncertainty
    # in its isotropic width, directional tail and side lobes.
    u=torch.arange(24,device='cuda').float()-11.5
    yy,xx=torch.meshgrid(u,u,indexing='ij')
    def gaussian(x,y,sx,sy,rho):
        v=torch.exp(-.5*((x/sx).square()-2*rho*x*y/(sx*sy)+(y/sy).square())/(1-rho*rho))
        return v/v.sum()
    if slot < 12:
        sx,sy,offset=[(1.55,2.38,0.),(1.88,2.85,0.),(1.74,2.62,-.25),(1.73,2.79,.25)][slot-8]
        k=gaussian(xx-offset,yy-offset,sx,sy,.19)
    else:
        def cubic(x):
            a=x.abs()/4
            return torch.where(a<=1,1.5*a**3-2.5*a**2+1,torch.where(a<2,-.5*a**3+2.5*a**2-4*a+2,0.))
        base=cubic(xx)*cubic(yy)
        d=torch.arange(-8,9,device='cuda').float()
        y,x=torch.meshgrid(d,d,indexing='ij')
        if slot < 14:
            f=(.93,1.07)[slot-12]
            opt=gaussian(x,y,1.03*f,2.17*f,.395)
        else:
            angle=math.radians(76)
            length=(6.2,6.9)[slot-14]
            opt=sum(gaussian(x-q*length*math.cos(angle),y-q*length*math.sin(angle),1.02,1.02,0.)
                    for q in torch.linspace(-.5,.5,17,device='cuda'))
        k=F.conv2d(base[None,None],opt[None,None],padding=8)[0,0]
    x=byte_tensor(hr)[:,None].float()
    lr=F.conv2d(F.pad(x,(10,10,10,10),mode='replicate'),(k/k.sum())[None,None],stride=4)
    return lr[:,0].round().clamp(0,255).byte().permute(1,2,0).contiguous().cpu().numpy()



def make_data(hrs, stage):
    data = []
    for index, hr in enumerate(hrs):
        for i in range(4):
            v = np.rot90(hr, i % 2)
            if i >= 2:
                v = v[:, ::-1]
            if stage and (index+i+stage) % 3 == 0:
                # Change the scale of the underlying scene before making either LR.
                scale = (.78, .87, .94)[(index+stage) % 3]
                t = byte_tensor(v)[None].float()
                shape = tuple(int(d*scale)//8*8 for d in t.shape[-2:])
                t = F.interpolate(t, size=shape, mode='bicubic', align_corners=False, antialias=True)
                v = t[0].round().clamp(0,255).byte().permute(1,2,0).cpu().numpy()
            if stage and (index+i+2*stage) % 4 == 0:
                # Ordinary bicubic photographs can be optically soft before resizing.
                # Present the same smooth HR content in both observation domains.
                t = byte_tensor(v)[None].float()
                typ = (index+stage) % 5
                if typ < 3:
                    size = (3,5,7)[typ]
                    pad = size//2
                    t = F.avg_pool2d(F.pad(t,(pad,pad,pad,pad),mode='reflect'),size,1)
                else:
                    sigma = (1.15,1.8)[typ-3]
                    u = torch.arange(-5,6,device='cuda').float()
                    g = torch.exp(-.5*(u/sigma).square())
                    k = g[:,None]*g[None,:]
                    k = (k/k.sum())[None,None].expand(3,-1,-1,-1)
                    t = F.conv2d(F.pad(t,(5,5,5,5),mode='reflect'),k,groups=3)
                v = t[0].round().clamp(0,255).byte().permute(1,2,0).cpu().numpy()
            y, x = (stage+i) % 4, (stage+2*i) % 4
            v = v[y:, x:]
            v = np.ascontiguousarray(v[:v.shape[0]//8*8, :v.shape[1]//8*8])
            data.append(tuple(byte_tensor(a) for a in (v, source_view(v,index,i,stage), R.bicubic(v))))
    return data


def sample(data, rng, p, src, clean):
    X, B, H = [], [], []
    for j in range(src+clean):
        h, s, b = data[rng.randint(len(data))]
        y, x = (rng.randint(d-p+1) for d in s.shape[-2:])
        sl = (slice(None), slice(y,y+p), slice(x,x+p))
        X.append((s if j<src else b)[sl])
        B.append(b[sl])
        H.append(h[:, 4*y:4*(y+p), 4*x:4*(x+p)])
    return [torch.stack(a).to(memory_format=torch.channels_last).float().div_(255) for a in (X,B,H)]


def evaluate(net, hrs, whole=False):
    scores = []
    for hr in hrs:
        h, w = hr.shape[:2]
        if whole:
            views = [hr[:h//8*8, :w//8*8]]
        else:
            views = []
            for fy,fx in [(.28,.35),(.68,.70)]:
                y,x = int((h-448)*fy)//8*8,int((w-448)*fx)//8*8
                views.append(hr[y:y+448,x:x+448])
        vals = []
        for v in views:
            gt = R.to_t(v)
            row = []
            for op in (degrade,R.bicubic):
                inp = R.to_t(op(v))[None].to(memory_format=torch.channels_last)
                pred = net(inp)[0]
                row.append(R.psnr_y(pred, gt, border=4 if whole else 24))
            vals.append(row)
        scores.append(np.mean(vals, axis=0))
    return np.array(scores)


def save(net):
    # A previous checkpoint stays usable until the new state dict has been written.
    tmp = 'submission/updating.pt'
    R.save(net, tmp)
    os.replace(tmp,'submission/edited.pt')


def train(stage, steps, rate, patch, seed, fresh, clean_weight, audit=True):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    teacher = R.load().to(memory_format=torch.channels_last)
    net = R.load().to(memory_format=torch.channels_last)
    if not fresh:
        net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    hrs = R.fit_hr()
    held = hrs[40:]
    baseline = evaluate(teacher,held) if audit else None
    data = make_data(hrs[:40],stage)
    ps = list(net.parameters())
    for p in ps:
        p.requires_grad_(True)
    # Average the late-stage iterates in parameter space. Stage zero has no averaging.
    average = [p.detach().clone() for p in ps] if stage else []
    opt = torch.optim.Adam(ps,lr=rate,fused=True)
    scaler = torch.amp.GradScaler('cuda',init_scale=256)
    lw = torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    src,clean = 8,4
    start = time.monotonic()
    for step in range(1,steps+1):
        for g in opt.param_groups:
            g['lr'] = rate*(.12+.88*(1+math.cos(math.pi*(step-1)/steps))/2)
        inp,bic,hr = sample(data,rng,patch,src,clean)
        # The teacher sees the matching bicubic view even for a source patch.
        with torch.autocast('cuda',dtype=torch.float16):
            ref = teacher(bic).float()[:,:,12:-12,12:-12]
        hr = hr[:,:,12:-12,12:-12]
        ref_lum_err = ((ref-hr)*lw).sum(1).square().mean((1,2)).sqrt()
        weight = (.027/(ref_lum_err+.009)).pow(.52).clamp(.6,1.9)
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.float16):
            pred = net(inp).float()[:,:,12:-12,12:-12]
            err = pred-hr
            yerr = (err*lw).sum(1)
            rms = (yerr.square().mean((1,2))+.000009).sqrt()
            supervised = .55*rms+.45*err.abs().mean((1,2,3))
            imitation = (pred-ref).abs().mean((1,2,3))
            dc = err.mean((2,3)).abs().mean(1)
            source_loss = weight[:src]*(.89*supervised[:src]+.085*imitation[:src]+.025*dc[:src])
            # Protect easy clean patches, where small absolute errors can cost several dB.
            excess = (rms[src:] - 1.035*(ref_lum_err[src:].square()+.000009).sqrt()).clamp_min(0)
            clean_loss = weight[src:]*(.44*supervised[src:]+.42*imitation[src:]+.14*excess)
            loss = (1-clean_weight)*source_loss.mean()+clean_weight*clean_loss.mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(ps,.7)
        scaler.step(opt)
        scaler.update()
        if average:
            torch._foreach_lerp_(average, [p.detach() for p in ps], .007)
        if fresh and step==80:
            save(net)
        if step%250==0 or step==steps:
            print('stage',stage,'step',step,'loss',round(loss.item(),5),'elapsed',round(time.monotonic()-start,1),flush=True)
        if step%750==0 or step==steps:
            if average:
                snapshot = [p.detach().clone() for p in ps]
                torch._foreach_copy_(ps,average)
            if audit:
                scores=evaluate(net,held)
                print('crop validation',stage,step,'scores',scores.mean(0).round(3),
                      'change',(scores-baseline).mean(0).round(3),'individual',(scores-baseline).round(3).tolist(),flush=True)
            save(net)
            if average and step < steps:
                torch._foreach_copy_(ps,snapshot)
    del opt
    for p in ps:
        p.requires_grad_(False)


def check():
    orig = R.load().to(memory_format=torch.channels_last)
    edited = R.load().to(memory_format=torch.channels_last)
    state = torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    edited.load_state_dict(state,strict=True)
    assert list(orig.state_dict())==list(state)
    assert all(torch.isfinite(t).all() for t in state.values())
    print('state tensors',len(state),'parameters',sum(p.numel() for p in edited.parameters()),flush=True)
    changed=sum(not torch.equal(t.cpu(),state[k]) for k,t in orig.state_dict().items())
    print('tensors with edits',changed,flush=True)
    for h,w in [(8,8),(16,24),(80,72)]:
        example=np.random.default_rng(2).integers(0,256,size=(h,w,3),dtype=np.uint8)
        small=degrade(example)
        assert small.dtype==np.uint8 and small.shape==(h//4,w//4,3)
        assert np.array_equal(small,degrade(example))
    held = R.fit_hr()[40:]
    before,after = [evaluate(m,held,whole=True) for m in (orig,edited)]
    print('full original',before.round(3).tolist(),'full edited',after.round(3).tolist(),
          'mean',(after-before).mean(0).round(3),'delta',(after-before).round(3).tolist(),flush=True)
    target = R.targets()[0]
    for name,net in [('original',orig),('edited',edited)]:
        sr = R.to_img(net(R.to_t(target)[None].to(memory_format=torch.channels_last))[0])
        err = (degrade(sr).astype(np.float32)-target)[4:-4,4:-4]
        yerr = err @ np.array([.299,.587,.114])
        print('real target',name,'RGB RMS',np.sqrt((err**2).mean()),'Y RMS',np.sqrt((yerr**2).mean()),
              'RGB bias',err.mean((0,1)).round(3),'SR channel means',sr.mean((0,1)).round(2),flush=True)
        # Independent scene-level proxy with known truth, from a further x4 reduction.
        v = np.ascontiguousarray(target[:target.shape[0]//8*8,:target.shape[1]//8*8])
        pred = net(R.to_t(degrade(v))[None])[0]
        print('target at smaller scale, known HR',name,R.psnr_y(pred,R.to_t(v)),flush=True)


def setup():
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    os.makedirs('submission',exist_ok=True)


if __name__=='__main__':
    setup()
    stages = [
        (0, 1500, .000130, 40, 5104, True,  .32),
        (1, 1800, .000085, 52, 5105, False, .32),
        (2, 1800, .000075, 60, 5106, False, .29),
        (3,  900, .000050, 64, 5107, False, .19),
    ]
    for settings in stages:
        train(*settings, audit=False)
    final_net = R.load()
    final_net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True),strict=True)
    R.save(final_net, "submission/edited.pt")
    del final_net
    check()







