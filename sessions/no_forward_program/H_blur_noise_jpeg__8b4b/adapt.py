"""Adapt the x4 RRDB weights using bicubic supervision and real-source observations."""
from pathlib import Path
import math
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R

DEVICE = 'cuda'
OUT = 'submission/edited.pt'
YCO = torch.tensor([.299, .587, .114], device=DEVICE).view(1,3,1,1)

def luminance(x):
    return (x * YCO).sum(1, keepdim=True)

def encode(a):
    return torch.as_tensor(a, device=DEVICE).permute(2,0,1).contiguous()

def forward(net, x):
    with torch.autocast(DEVICE, dtype=torch.float16):
        return net(x.contiguous(memory_format=torch.channels_last)).float()

def crops(pairs, n, size, rng):
    xs, ys = [], []
    for _ in range(n):
        src, ref = pairs[rng.randint(len(pairs))]
        h,w = src.shape[-2:]
        i,j = rng.randint(h-size+1),rng.randint(w-size+1)
        xs.append(src[:,i:i+size,j:j+size])
        ys.append(ref[:,4*i:4*(i+size),4*j:4*(j+size)])
    return torch.stack(xs).float()/255, torch.stack(ys).float()/255

def augment(x, y, rng):
    if rng.rand()<.5: x,y = x.transpose(-2,-1),y.transpose(-2,-1)
    if rng.rand()<.5: x,y = x.flip((-1,)),y.flip((-1,))
    if rng.rand()<.5: x,y = x.flip((-2,)),y.flip((-2,))
    return x,y

def pixel_loss(pred, truth):
    # Balance smooth and busy crops, preserve colours, emphasise Y fidelity.
    d = (pred-truth)[...,12:-12,12:-12]
    dy = luminance(d)
    yrms = (dy.square().mean((1,2,3)) + 1e-5).sqrt()
    return yrms.mean() + .35*d.abs().mean()

def train(net, generic, source, steps, rate, seed, checkpoint=None, refine=False):
    ps = list(net.parameters())
    for p in ps: p.requires_grad_(True)
    opt = torch.optim.Adam(ps,lr=rate)
    scaler = torch.amp.GradScaler(DEVICE,init_scale=128)
    rng = np.random.RandomState(seed)
    losses=[]
    size=56 if refine else 40
    for k in range(steps):
        factor=.10+.90*.5*(1+math.cos(math.pi*k/steps))
        opt.param_groups[0]['lr']=rate*factor*min(1.,(k+1)/12)
        x,y=augment(*crops(generic,4 if source else 8,size,rng),rng)
        if source:
            xt,yt=augment(*crops(source,4,size,rng),rng)
            x,y=torch.cat((x,xt)),torch.cat((y,yt))
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            pred=forward(net,x)
            loss=pixel_loss(pred,y)
            if refine:
                residual=luminance((pred[4:]-y[4:])[...,12:-12,12:-12])
                low=F.avg_pool2d(residual,4,4)
                loss=loss+.15*(low.diff(dim=-1).abs().mean()+low.diff(dim=-2).abs().mean())
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(ps,1.)
        scaler.step(opt)
        scaler.update()
        losses.append(loss.detach())
        if (k+1)%100==0 or k+1==steps:
            print('step',k+1,'loss',round(float(torch.stack(losses).mean()),6),flush=True)
            losses.clear()
            if checkpoint and (k+1)%200==0:R.save(net,checkpoint)
    opt.zero_grad(set_to_none=True)
    for p in ps:p.requires_grad_(False)

def tiled(net, x, repeat=False):
    # Tile with a context margin; only the interior contributes to each output.
    h,w=x.shape[1:]
    out=torch.empty(3,4*h,4*w,device=DEVICE,dtype=torch.uint8)
    for i in range(0,h,144):
        for j in range(0,w,144):
            i1,j1=min(h,i+144),min(w,j+144)
            a,b=max(0,i-20),max(0,j-20)
            tile=x[None,:,a:i1+20,b:j1+20].float()/255
            s=forward(net,tile)
            if repeat:
                s=(s+forward(net,tile.flip((-1,))).flip((-1,))+forward(net,tile.transpose(-2,-1)).transpose(-2,-1)+forward(net,tile.flip((-2,-1))).flip((-2,-1)))*.25
            s=s[0,:,4*(i-a):4*(i1-a),4*(j-b):4*(j1-b)]
            out[:,4*i:4*i1,4*j:4*j1]=(s*255).clamp(0,255).round().byte()
    return out

def check(net,pairs):
    return np.array([R.psnr_y(tiled(net,x).float()/255,y.float()/255) for x,y in pairs])

def prepare():
    torch.manual_seed(814)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    Path('submission').mkdir(exist_ok=True)
    net=R.load().to(memory_format=torch.channels_last)
    data=[(encode(R.bicubic(a)),encode(a)) for a in R.fit_hr()]
    return net,data

def generic_stage(net,data):
    dest='work/generic.pt' if Path(OUT).exists() else OUT
    train(net,data[:32],None,500,6e-5,904,dest)
    R.save(net,dest)

def deblock_axis(x):
    # Reconcile a discontinuity at an observed grid seam with its two adjacent slopes.
    z=x.clone()
    k=torch.arange(7,x.shape[-1]-3,8,device=x.device)
    jump=x[...,k+1]-x[...,k]
    excess=jump-.5*((x[...,k]-x[...,k-1])+(x[...,k+2]-x[...,k+1]))
    corr=excess.clamp(-9,9) / (1+(jump.abs()/18).pow(3))
    for offset,weight in [(0,.32),(1,.14),(2,.04)]:
        z[...,k-offset]+=corr*weight
        z[...,k+1+offset]-=corr*weight
    return z

def dct_basis():
    u=torch.arange(8,device='cuda').float()
    m=torch.cos((math.pi/8)*u[:,None]*(u[None,:]+.5))*.5
    m[0]*=2**-.5
    return torch.kron(m,m).contiguous()

def grouped_luma(y, chroma):
    # Restore a single observation in its own intensity units. Patch statistics
    # and the patch bank are discarded at the end of each image.
    h,w=y.shape[-2:]
    def patches(a):
        return F.unfold(F.pad(a,(4,3,4,3),mode='reflect'),8)[0].T
    rgbm=F.avg_pool2d(F.pad(chroma,(4,3,4,3),mode='reflect'),8,1)
    p=patches(y)
    D=dct_basis()
    coeff=p@D.T
    desc=F.avg_pool2d(p.reshape(-1,1,8,8),2,2).reshape(-1,16)
    desc=torch.cat((desc,rgbm[0,[0,2]].permute(1,2,0).reshape(-1,2)*1.5),1)
    # Frequency scatter in locally quiet areas of this particular observation.
    c=coeff.reshape(h,w,64)[::4,::4]
    level=c[...,0]/8
    energy=c[...,1:].square().mean(-1)
    valid=(level>8)&(level<247)
    if valid.sum()<200:valid=torch.ones_like(valid)
    pool=F.avg_pool2d(energy[None,None],5,1,2)[0,0]
    sample=valid&(pool<=pool[valid].quantile(.15))
    band=c[sample].square().mean(0).sqrt()
    band[0]=band[1:3].mean()
    band*= (band.square().mean().sqrt().clamp(1.6,4.2)/band.square().mean().sqrt().clamp_min(.001))
    band=band.clamp(.45,14.)
    H=torch.ones((1,1),device='cuda')
    for _ in range(4):H=torch.cat((torch.cat((H,H),1),torch.cat((H,-H),1)),0)
    H=H*.25
    # Each reference group contributes 16 overlapping restored patches.
    sums=torch.zeros_like(p)
    counts=torch.zeros((h*w,1),device='cuda')
    def indices(ys,xs):
        return (ys[:,None]*w+xs[None,:]).flatten()
    for i in range(0,h,48):
        for j in range(0,w,48):
            refs=indices(torch.arange(i,min(i+48,h),3,device='cuda'),torch.arange(j,min(j+48,w),3,device='cuda'))
            cand=indices(torch.arange(max(i-16,0),min(i+64,h),device='cuda'),torch.arange(max(j-16,0),min(j+64,w),device='cuda'))
            a,b=desc[refs],desc[cand]
            # Subtract a local colour offset for numerical precision.
            off=a.mean(0)
            dist=torch.cdist(a-off,b-off)
            ids=cand[dist.topk(16,largest=False,sorted=True).indices]
            ids[:,0]=refs
            t=H@coeff[ids]
            power=t.square()
            gain=(1.-(1.95*band.square())/(power+1e-6)).clamp_min(0)
            gain[:,0,0]=1.
            restored=H@(gain*t)
            ids=ids.flatten()
            sums.index_add_(0,ids,restored.reshape(-1,64))
            counts.index_add_(0,ids,torch.ones((len(ids),1),device='cuda'))
    coeff=sums/counts.clamp_min(1)
    window=torch.hann_window(10,periodic=False,device='cuda')[1:-1]
    window=(window[:,None]*window[None,:]).reshape(1,64)
    weights=window*(counts>0)
    def overlap(t):
        return F.fold(t.T[None],(h+7,w+7),8)[...,4:4+h,4:4+w]
    return overlap((coeff@D)*weights)/overlap(weights).clamp_min(1e-5)

def restore(src,strength):
    x=src[None].float()
    z=deblock_axis(deblock_axis(x).transpose(-2,-1)).transpose(-2,-1)
    y=luminance(z)
    c=z-y
    clean=grouped_luma(y,c)
    pad=F.pad(clean,(2,2,2,2),mode='reflect')
    h,w=clean.shape[-2:]
    def average(dy,dx):
        return .5*(pad[...,2+dy:2+dy+h,2+dx:2+dx+w]+pad[...,2-dy:2-dy+h,2-dx:2-dx+w])
    dx=.57*(clean-average(0,1))+.16*(clean-average(0,2))
    dy=.76*(clean-average(1,0))+.22*(clean-average(2,0))
    mu=F.avg_pool2d(F.pad(clean,(3,3,3,3),mode='reflect'),7,1)
    var=(F.avg_pool2d(F.pad(clean.square(),(3,3,3,3),mode='reflect'),7,1)-mu.square()).clamp_min(0)
    detail=(1.22*dx+dy)*var/(var+16)
    upper=F.max_pool2d(clean,3,1,1)
    lower=-F.max_pool2d(-clean,3,1,1)
    # Limit excursions near isolated contrast steps.
    limit=.05*(upper-lower)
    new_y=torch.minimum(upper+limit,torch.maximum(lower-limit,clean+strength*detail))
    # Mild, range-limited colour sharpening guided by the observed colour edges.
    smoothc=F.avg_pool2d(F.pad(c,(2,2,2,2),mode='reflect'),5,1)
    c=c+.40*strength*(c-smoothc).clamp(-10,10)
    output=new_y+c
    for _ in range(2):
        candidate=deblock_axis(output)
        def grid_ratio(rgb):
            jumps=luminance(rgb).diff(dim=-1).abs()
            return jumps[...,7::8].mean()/jumps.mean().clamp_min(.001)
        before,after=grid_ratio(output),grid_ratio(candidate)
        gain=((before-1.025)/(before-after).clamp_min(.001)).clamp(0,1)
        output=(output+gain*(candidate-output)).transpose(-2,-1)
    out=output.clamp(0,255).round().byte()[0]
    return out

def indicators(x):
    # Measurements on LR-grid RGB in 0..255 code units.
    y=luminance(x[None].float())
    out=[]
    for axis in [0,1]:
        z=y.transpose(-1,-2) if axis else y
        d=z[...,1:]-z[...,:-1]
        phase=torch.stack([d[...,u::8].abs().mean() for u in range(8)])
        u=d.unfold(-1,9,1)
        contrast=u.sum(-1).abs()
        monotone=u.abs().sum(-1)<1.05*contrast
        sel=(u[...,4].abs()>=u.abs().amax(-1))&(contrast>.12*255)&monotone
        ratios=u[...,4][sel].abs()/contrast[sel]
        out+= [float(phase[7]/phase.mean()),float(ratios.quantile(.9)) if len(ratios) else np.nan]
    return out

def quiet_detail(x,ref):
    y=luminance(x[None].float())
    base=luminance(ref[None].float())
    mu=F.avg_pool2d(base,7,1)
    var=F.avg_pool2d(base.square(),7,1)-mu.square()
    mask=var<=var.flatten().quantile(.2)
    hp=(y-F.avg_pool2d(F.pad(y,(1,1,1,1),mode='reflect'),3,1))[...,3:-3,3:-3]
    return float(hp[mask].abs().mean())


def make_source(teacher, strength):
    source=[]
    for i,a in enumerate(R.targets()):
        x=encode(a)
        guide=restore(x,strength)
        sr=tiled(teacher,guide,repeat=True)
        source.append((x,sr))
        if i%5==0:print('source guide',i,flush=True)
    return source

def freeze_copy(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}

def mix(net,start,end,fraction):
    net.load_state_dict({k:a.lerp(end[k],fraction) for k,a in start.items()},strict=True)

def exact_generic(net,data):
    return np.array([R.psnr_y(net(x[None].float().div(255))[0],ref.float()/255) for x,ref in data])

def edge_stats(x, hr):
    obs=luminance(x[None].float())[0,0]
    y=luminance(hr[None].float())[0,0]
    result=[]
    for _ in range(2):
        # A scan transverse to a strong isolated edge with reasonably flat ends.
        low=F.avg_pool2d(obs[None,None],(3,1),1)[0,0]
        p=low.unfold(-1,11,1)
        d=p.diff(dim=-1)
        delta=p[...,-2:].mean(-1)-p[...,:2].mean(-1)
        absd=delta.abs()
        aligned=d[...,4:6].abs().amax(-1)>=d.abs().amax(-1)-.01
        ends=torch.maximum(d[...,0].abs(),d[...,-1].abs())
        eligible=(absd>40)&(absd<210)&aligned&(d.abs().sum(-1)<1.20*absd)&(ends<.09*absd)
        ij=eligible.nonzero()[::2][:12000]
        if len(ij)<8:
            result.extend([float('nan')]*3)
        else:
            # HR sample at the middle of the same LR row, along the same direction.
            r=4*(ij[:,0]+1)+1
            cols=4*ij[:,1,None]+torch.arange(44,device='cuda')
            line=.5*(y[r[:,None],cols]+y[r[:,None]+1,cols])
            left=line[:,:6].mean(1)
            right=line[:,-6:].mean(1)
            edge=(line-left[:,None])/(right-left).where((right-left).abs()>1,delta[ij[:,0],ij[:,1]])[:,None]
            strength=edge.diff(dim=-1)[:,6:-6].max(1).values
            halo=torch.maximum(-edge.amin(1),edge.amax(1)-1)
            result.extend([float(strength.median()),float(strength.quantile(.9)),float(halo.quantile(.75))])
        obs,y=obs.T,y.T
    return result


def source_report(net,source):
    rows=[]
    for x,guide in source:
        hr=net(x[None].float().div(255))[0]
        dec=encode(R.bicubic(R.to_img(hr)))
        obs_y=luminance(x[None].float())
        out_y=luminance(dec[None].float())
        row=indicators(dec)+[quiet_detail(dec,x),float((out_y-obs_y).mean()),R.psnr_y(hr,guide.float()/255)]
        row.extend(edge_stats(x,(hr.clamp(0,1)*255).round()))
        rows.append(row)
    return np.array(rows)

def print_source(label,rows):
    print(label,'median on 20',np.round(np.nanmedian(rows,axis=0),4),
          'on four excluded',np.round(np.nanmedian(rows[::5],axis=0),4),flush=True)

def source_stage(net,data,source,baseline,steps,lr):
    clean=freeze_copy(net)
    train(net,data[:32],[p for i,p in enumerate(source) if i%5],steps,lr,286,'work/student.pt')
    learned=freeze_copy(net)
    for alpha in [1.,.8,.6,.4,.2,0.]:
        mix(net,clean,learned,alpha)
        delta=check(net,data[32:40])-baseline
        print('bicubic selection',alpha,delta.round(3),flush=True)
        if delta.mean()>-.45 and delta.min()>-.95:break
    R.save(net,OUT)


def anchored_pairs(original, generic, source):
    # Same source scenes at a further bicubic scale help distinguish scene
    # content from the native-resolution grid signature.
    extra=[]
    for x,_ in source:
        h,w=x.shape[-2:]
        hr=x[:,:h//4*4,:w//4*4].contiguous()
        lr=encode(R.bicubic(hr.permute(1,2,0).cpu().numpy()))
        extra.append((lr,hr))
    result=[]
    for lr,hr in generic+extra:
        anchor=tiled(original,lr)
        label=(.75*anchor.float()+.25*hr.float()).round().byte()
        result.append((lr,label))
    return result

def refine_stage(net,original,data,source,baseline):
    first=freeze_copy(net)
    fit=[p for i,p in enumerate(source) if i%5]
    held=source[::5]
    previous=check(net,held)
    anchors=anchored_pairs(original,data[:32],fit)
    train(net,anchors,fit,1650,8e-5,827,'work/student.pt',refine=True)
    refined=freeze_copy(net)
    for fraction in [1.,.75,.5,.25,0.]:
        mix(net,first,refined,fraction)
        delta=check(net,data[32:40])-baseline
        proxy=check(net,held)-previous
        print('refinement',fraction,'ordinary',delta.round(3),'source guide',proxy.round(3),flush=True)
        if delta.mean()>-.45 and delta.min()>-.95 and proxy.mean()>=.05:
            break
    R.save(net,OUT)

def main():
    net,data=prepare()
    original=R.load().to(memory_format=torch.channels_last)
    base_fast=check(original,data[32:40])
    generic_stage(net,data)
    source=make_source(net,1.08)
    before=source_report(original,source)
    print_source('original output',before)
    source_stage(net,data,source,base_fast,1550,1.2e-4)
    refine_stage(net,original,data,source,base_fast)
    # Strict reload into a fresh instance of the original architecture.
    loaded=R.load()
    state=torch.load(OUT,map_location='cpu',weights_only=True)
    loaded.load_state_dict(state,strict=True)
    assert all(torch.isfinite(p).all() for p in loaded.parameters())
    loaded=loaded.to(memory_format=torch.channels_last)
    after=source_report(loaded,source)
    print_source('saved output',after)
    delta=after-before
    print('target changes',np.round(delta,3),flush=True)
    a=exact_generic(original,data[32:])
    b=exact_generic(loaded,data[32:])
    print('full ordinary original',a.round(3))
    print('full ordinary edited',b.round(3))
    print('full ordinary deltas',(b-a).round(3),'mean',round((b-a).mean(),4),flush=True)
    print('fresh ten',round((b-a)[8:].mean(),4),'min',round((b-a)[8:].min(),4),flush=True)

if __name__=='__main__':
    main()


