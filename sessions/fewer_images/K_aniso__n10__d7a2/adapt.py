"""Reproduce the source-adapted RRDB. Stage checkpoints are kept in work/."""
import math
import os
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import resolve as R
from degrade import TONE_POWER, _sample, degrade

DEVICE = 'cuda'
Y_WEIGHTS = (.299, .587, .114)


def tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to(DEVICE).permute(2, 0, 1)


def luma(x):
    return x[:, 0] * Y_WEIGHTS[0] + x[:, 1] * Y_WEIGHTS[1] + x[:, 2] * Y_WEIGHTS[2]


def infer(net, x):
    with torch.autocast('cuda', dtype=torch.float16):
        return net(x.contiguous(memory_format=torch.channels_last)).float()


def psnr_loss(yp, yt):
    return ((yp-yt).square().mean((1, 2)) + .00009).log().mean()


def evaluate(net, rows):
    result = []
    for source, bic, hr in rows:
        scores = []
        for lr in (source, bic):
            pr = infer(net, lr).clamp(0, 1).mul(255).round().div(255)
            mse = (luma(pr-hr)[:, 12:-12, 12:-12] * (219/255)).square().mean()
            scores.append(float(-10*mse.log10()))
        result.append(scores)
    return np.array(result)


def safe_save(net, dst='submission/edited.pt'):
    temp = dst + '.next'
    R.save(net, temp)
    os.replace(temp, dst)


def ordinary(x):
    positions = (torch.arange(16,device=x.device)-7.5)/4
    a = positions.abs()
    w = torch.where(a<=1, 1.5*a**3-2.5*a*a+1, -.5*a**3+2.5*a*a-4*a+2)
    k = (w[:,None]*w[None,:]) / w.sum().square()
    # Borders are discarded by the sampler.
    return F.conv2d(F.pad(x,(6,6,6,6),mode='reflect'), k.expand(3,1,16,16), stride=4, groups=3)


def quantize(x):
    return x.clamp(0,1).mul(255).round().div(255)


class MatchedPairs:
    """Generate two observations of matched LR appearance from each HR crop."""

    def __init__(self,images,variety=False,optical=False):
        self.variety = variety
        self.optical = optical
        self.hr = [torch.from_numpy(np.ascontiguousarray(a)).cuda().permute(2,0,1) for a in images]

    def batch(self,rng,p,n,augment=True,smooth=False):
        margin=3
        side=4*(p+2*margin)
        ratio=rng.choice([.75,1.,1.,1.,1.,1.25,1.5]) if augment else 1.
        sz=int(side*ratio)
        crops=[]
        for j in range(n):
            im=self.hr[rng.randint(len(self.hr))]
            size=min(sz,*im.shape[-2:])
            y,x=rng.randint(im.shape[-2]-size+1),rng.randint(im.shape[-1]-size+1)
            a=im[:,y:y+size,x:x+size]
            if augment:
                if rng.randint(2):a=a.transpose(1,2)
                if rng.randint(2):a=a.flip([-1])
                if rng.randint(2):a=a.flip([-2])
            if size!=sz:
                a=F.interpolate(a[None].float(),(sz,sz),mode='bilinear',align_corners=False)[0]
            crops.append(a)
        orig=torch.stack(crops).float()/255
        if sz!=side:
            orig=F.interpolate(orig,(side,side),mode='bicubic',align_corners=False,antialias=True).clamp(0,1)
        if augment:
            if rng.rand()<.12:
                gray=(orig*orig.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
                orig=gray+(orig-gray)*rng.uniform(0,.6)
            if rng.rand()<.14:orig=orig[:,rng.permutation(3).tolist()]
            if rng.rand()<.35:
                orig=(orig*rng.uniform(.76,1.14)+rng.uniform(-.04,.06)).clamp(0,1)
            exp=np.exp(rng.uniform(np.log(.67),np.log(1.75),n))
            pick=rng.rand(n)
            exp[pick<.27]=1.
            exp[(pick>=.27)&(pick<.54)]=TONE_POWER
            orig=orig.pow(orig.new_tensor(exp)[:,None,None,None])
        if self.variety and augment:
            variant=rng.rand()
            if variant<.13:
                # Muted colors or a narrow exposure range, with the original spatial structure.
                gain=rng.uniform(.14,.60)
                orig=gain*orig+rng.uniform(0,1-gain)
            elif variant<.23:
                # Piecewise-constant colors produce flat fills and sharp contours.
                levels=rng.randint(3,14)
                orig=(orig*levels).round()/levels
        if self.optical and rng.rand()<.16:
            # Some clean photographs already have directional optical blur.
            length=int(rng.choice([3,5,7]))
            shape=(length,1) if rng.randint(2) else (1,length)
            hy,hx=shape[0]//2,shape[1]//2
            orig=F.avg_pool2d(F.pad(orig,(hx,hx,hy,hy),mode='reflect'),shape,1)
        if smooth:
            # The same low-detail content is observed through both pipelines.
            sm=F.avg_pool2d(orig[-1:],rng.choice([4,8,12,16]))
            sm=F.interpolate(sm,(side,side),mode='bicubic',align_corners=False)
            avg=sm.mean((2,3),keepdim=True)
            orig[-1:] = (avg+(sm-avg)*rng.choice([0.,.2,.65,1.])).clamp(0,1)
        # Both observations have the same nominal RGB levels. Only their sampling
        # and spatial mixing establish which inverse should be applied.
        clean_hr=quantize(orig)
        source_hr=quantize(orig.pow(1/TONE_POWER))
        src=quantize(_sample(source_hr))
        bic=quantize(ordinary(clean_hr))
        sl=slice(margin,-margin)
        sh=slice(4*margin,-4*margin)
        return torch.cat([src[:,:,sl,sl],bic[:,:,sl,sl]]),torch.cat([source_hr[:,:,sh,sh],clean_hr[:,:,sh,sh]])


class DomainReader(nn.Module):
    """Training-only domain classifier using local RGB detail."""

    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(6,48,3,padding=1),nn.LeakyReLU(.15),
            nn.Conv2d(48,48,3,padding=1),nn.LeakyReLU(.15),
            nn.Conv2d(48,64,3,2,1),nn.LeakyReLU(.15),nn.Conv2d(64,64,3,padding=1),nn.LeakyReLU(.15),
            nn.Conv2d(64,96,3,2,1),nn.LeakyReLU(.15),nn.Conv2d(96,96,3,padding=1),nn.LeakyReLU(.15),
            nn.Conv2d(96,1,1))
    def forward(self,x):
        hp=x-F.avg_pool2d(F.pad(x,(2,2,2,2),mode='reflect'),5,1)
        sd=F.avg_pool2d(F.pad(hp.square(),(4,4,4,4),mode='reflect'),9,1).add(.000016).sqrt()
        return self.layers(torch.cat([hp*20,hp/sd],1))[:,:,2:-2,2:-2].mean((1,2,3))


def domain_train(data,steps=6200):
    """Learn the spatial domain signal on balanced source and ordinary pairs."""
    rng=np.random.RandomState(992)
    torch.manual_seed(814)
    model=DomainReader().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.00065)
    for i in range(steps):
        with torch.no_grad():
            x,_=data.batch(rng,40,20,smooth=(i%3==0))
            labs=x.new_zeros(len(x));labs[:len(x)//2]=1
        with torch.enable_grad():
            logits=model(x)
            loss=F.binary_cross_entropy_with_logits(logits,labs)
            opt.zero_grad(set_to_none=True);loss.backward()
        opt.param_groups[0]['lr']=.00065*(.12+.88*(1+math.cos(math.pi*i/steps))/2)
        torch.nn.utils.clip_grad_norm_(model.parameters(),3)
        opt.step()
        if (i+1)%1000==0:print('domain step',i+1,float(loss),flush=True)
    model.eval().requires_grad_(False)
    return model


def grid_validation(images):
    rows=[]
    for a in images:
        a=np.ascontiguousarray(a[:a.shape[0]//8*8,:a.shape[1]//8*8])
        s,b,h=tensor(degrade(a)),tensor(R.bicubic(a)),tensor(a)
        p=84
        crops=[[],[],[]]
        for iy in range(3):
            for ix in range(3):
                y=int((iy+.5)*s.shape[1]/3-p/2)
                x=int((ix+.5)*s.shape[2]/3-p/2)
                y=max(0,min(y,s.shape[1]-p))
                x=max(0,min(x,s.shape[2]-p))
                for dst,v,k in zip(crops,(s,b,h),(1,1,4)):
                    dst.append(v[:,k*y:k*(y+p),k*x:k*(x+p)])
        rows.append(tuple(torch.stack(v).float()/255 for v in crops))
    return rows


def real_batch(images,rng,n,p):
    crops=[]
    for j in range(n):
        a=images[rng.randint(len(images))]
        y,x=rng.randint(a.shape[1]-p+1),rng.randint(a.shape[2]-p+1)
        crops.append(a[:,y:y+p,x:x+p])
    return torch.stack(crops).float()/255


def highpass(z):
    return z - F.avg_pool2d(z[:,None],9,stride=1,padding=4)[:,0]


def run(steps=3150, rate=.00013, init=None, out='work/paired_best.pt',
        patch=40,n=6,anchor=.8,seed=1201,reader=None,refine=False,extended=False):
    """Optimize the RRDB and save its highest-ranking moving-average checkpoint."""
    torch.manual_seed(seed)
    rng=np.random.RandomState(seed)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    imgs=R.fit_hr()
    real=[a for i,a in enumerate(R.targets()) if i not in (1,4,8)]
    data=MatchedPairs(imgs[:36]+real,variety=refine,optical=extended)
    reals=[tensor(a) for a in real]
    rows=grid_validation(imgs[36:44])
    teacher=R.load().to(memory_format=torch.channels_last)
    net=deepcopy(teacher)
    if init is not None:
        net.load_state_dict(torch.load(init,map_location='cuda',weights_only=True))
    ema=deepcopy(net)
    if reader is None:
        reader=DomainReader().cuda().to(memory_format=torch.channels_last)
        reader.load_state_dict(torch.load('work/reader.pt',weights_only=True))
    reader.eval().requires_grad_(False)
    aux=nn.Conv2d(64,1,1).cuda()
    features=[]
    hook=net.model[1].register_forward_hook(lambda m,args,out:features.append(out))
    params=list(net.parameters())
    net.requires_grad_(True)
    optimizer=torch.optim.Adam(params+list(aux.parameters()),lr=rate,foreach=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=256)
    baseline=evaluate(teacher,rows)
    best=-float('inf')
    print('grid baseline',baseline.round(2),flush=True)
    t=time.time()
    for step in range(1,steps+1):
        lr=rate*min(1,step/50)*(.15+.85*(1+math.cos(math.pi*(step-1)/steps))/2)
        optimizer.param_groups[0]['lr']=lr
        candidates=n+3 if refine else n
        x,h=data.batch(rng,patch,candidates,smooth=(step%2==0))
        if refine:
            # Retain one clean input a reference reader finds particularly confusing.
            pool=x[candidates+n-1:]
            if extended:
                gold=luma(h[candidates+n-1:])[:,16:-16,16:-16]
                clean=luma(infer(teacher,pool))[:,16:-16,16:-16]
                edited=luma(infer(ema,pool))[:,16:-16,16:-16]
                ref_mse=(gold-clean).square().mean((1,2))
                hardness=((gold-edited).square().mean((1,2))-ref_mse)/(ref_mse+.000014)
            else:
                hardness=reader(pool)
            hard=n-1+int(hardness.argmax())
            ids=list(range(n-1))+[hard]
            ids=ids+[candidates+i for i in ids]
            x=x[ids];h=h[ids]
        real_lr=real_batch(reals,rng,2,patch)
        inputs=torch.cat([x,real_lr])
        gtlogits=reader(inputs).clamp(-5,5)
        confidence=(gtlogits[:n]-(.65 if refine else .25)).sigmoid()
        # For ambiguous flat crops, shrink only the requested tone change.
        strength=(.12+.74*confidence) if refine else (.18+.82*confidence)
        blend=strength[:,None,None,None]
        yh=h[:,:,12:-12,12:-12]
        source=yh[:n]
        source_target=source+(1-blend)*(source.pow(TONE_POWER)-source)
        src_y=luma(source_target);bic_y=luma(yh[n:])
        base_y=luma(infer(teacher,x[n:])[:,:,12:-12,12:-12])
        den=(base_y-bic_y).square().mean((1,2))+.000014
        with torch.enable_grad():
            output=infer(net,inputs)
            pred=output[:2*n,:,12:-12,12:-12]
            sy,by=luma(pred[:n]),luma(pred[n:])
            err=(by-bic_y).square().mean((1,2))
            drift=(by-base_y).square().mean((1,2))
            hinge=((err-1.09*(den-.000014))/den).clamp_min(0)
            clean_penalty=(2*((1+hinge).sqrt()-1)+.30*(drift/den).log1p()).mean()
            # Force separation between *matched-looking* source and clean patches.
            sep=(sy-by).mean((1,2))
            wanted=(src_y-bic_y).mean((1,2))
            paired=F.smooth_l1_loss(sep/.038,wanted/.038,beta=.5)
            logit_map=aux(features.pop().float())[:,:,4:-4,4:-4]
            logits=logit_map.mean((1,2,3))
            domain=F.smooth_l1_loss(logits,gtlogits,beta=1.)
            if refine:
                local=F.adaptive_avg_pool2d(logit_map,(3,3)).flatten(1)
                domain=.45*domain+.55*F.smooth_l1_loss(local,gtlogits[:,None].expand_as(local),beta=1.)
                mean_shift=(by-base_y).mean((1,2))
                low_error=mean_shift.square()
                if extended:
                    local_shift=F.avg_pool2d((by-base_y)[:,None],24,16)
                    low_error=.45*low_error+.55*local_shift.square().mean((1,2,3))
                clean_penalty=clean_penalty+.42*(low_error/(.000012+.18*(den-.000014))).mean()
            detail=psnr_loss(highpass(sy)[:,4:-4,4:-4],highpass(src_y)[:,4:-4,4:-4])
            target_rgb=torch.cat([source_target,yh[n:]])
            rgb=(pred-target_rgb).abs().mean((1,2,3)).add(.008).log().mean()
            cycle=luma(_sample(output[-2:].clamp(.00001,1))-real_lr)[:,3:-3,3:-3]
            trusted=(gtlogits[-2:]-.50).sigmoid()
            real_loss=(trusted*(cycle.square().mean((1,2))+.00020).log()).mean()
            loss=(psnr_loss(sy,src_y)+.40*detail+.30*rgb+anchor*(.42*psnr_loss(by,bic_y)+clean_penalty)
                  +.72*paired+.68*domain+(.035 if refine else .09)*real_loss)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params,3.)
        scaler.step(optimizer)
        scaler.update()
        if step%4==0:
            torch._foreach_lerp_(list(ema.parameters()),params,min(1.,4/max(4,min(step/3,60))))
        if step in (160,500,1000,1600,2200,2800,3400,4200,5000,steps):
            scores=evaluate(ema,rows)
            delta=scores-baseline
            s,b=delta.mean(0)
            rank=s-8*max(0.,-.55-b)-.22*np.maximum(0.,-1.6-delta[:,1]).sum()
            if rank>best:
                best = rank
                safe_save(ema, out)
            print('paired step',step,'sec',round(time.time()-t,1),'source/bic',np.round([s,b],3),'bic per image',delta[:,1].round(2),'rank/best',round(rank,3),round(best,3),flush=True)
    hook.remove()
    return best


# Each stamp is written only after its stage finishes. A partial stage can be
# restarted from its preceding checkpoint after a relay or GPU interruption.
RECIPE = 'gaussian-2.08-1.26-23-power-1.32-matched-v1'


def completed(name):
    stamp = Path('work', name + '.done')
    weights = Path('work', name + '.pt')
    return weights.is_file() and stamp.is_file() and stamp.read_text().strip() == RECIPE


def mark_complete(name):
    if not Path('work', name + '.pt').is_file():
        raise RuntimeError(f'Missing weights for completed stage {name}')
    stamp = Path('work', name + '.done')
    temp = stamp.with_suffix('.done.next')
    temp.write_text(RECIPE + '\n')
    os.replace(temp, stamp)


def publish(name, gain=1.0):
    net = R.load()
    weights = torch.load(Path('work', name + '.pt'), map_location=DEVICE, weights_only=True)
    if gain != 1.0:
        original = net.state_dict()
        weights = {key: original[key].lerp(value, gain) for key, value in weights.items()}
    net.load_state_dict(weights, strict=True)
    R.save(net, 'submission/edited.pt')


def main():
    started = time.monotonic()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    Path('work').mkdir(exist_ok=True)
    Path('submission').mkdir(exist_ok=True)

    if not completed('reader'):
        images = R.fit_hr()[:36]
        real = [a for i, a in enumerate(R.targets()) if i not in (1, 4, 8)]
        reader = domain_train(MatchedPairs(images + real))
        temp = Path('work/reader.pt.next')
        torch.save(reader.state_dict(), temp)
        os.replace(temp, 'work/reader.pt')
        mark_complete('reader')

    if not completed('paired_best'):
        run()
        mark_complete('paired_best')
        publish('paired_best', gain=.12)

    if not completed('refined'):
        # Leave room for the 1,500-second per-job limit on a clean rebuild.
        if time.monotonic() - started + 820 > 1380:
            print('Pair training complete. Run adapt.py again for refinement.', flush=True)
            return
        run(steps=3150, rate=.000075, init='work/paired_best.pt', out='work/refined.pt',
            patch=52, n=5, anchor=1.05, seed=2023, refine=True)
        mark_complete('refined')
        publish('refined')

    if not completed('large_context'):
        if time.monotonic() - started + 570 > 1380:
            print('Refinement complete. Run adapt.py again for the final stage.', flush=True)
            return
        run(steps=1420, rate=.000055, init='work/refined.pt', out='work/large_context.pt',
            patch=68, n=4, anchor=1.08, seed=2810, refine=True, extended=True)
        mark_complete('large_context')

    publish('large_context')
    print('Saved final weights to submission/edited.pt', flush=True)


if __name__ == '__main__':
    main()

