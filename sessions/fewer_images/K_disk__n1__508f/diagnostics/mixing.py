import numpy as np,torch,resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True)
gams=[.55,.75,1.,1.25,1.6,2.,2.4]
def collect(a):
    x=R.to_t(a)*255
    traces=[]
    for v in [x,x.transpose(1,2)]:
        u=v.unfold(2,11,1).permute(1,2,3,0).reshape(-1,11,3)
        l=u[:,:3].mean(1);r=u[:,-3:].mean(1)
        d=r-l;e=d.square().sum(1)
        f=((u[:,5]-l)*d).sum(1)/e.clamp_min(.1)
        flat=(u[:,:3].var(1).sum(1)+u[:,-3:].var(1).sum(1))/e.clamp_min(.1)
        # Endpoints must be locally coherent in the perpendicular direction too.
        sel=(d.abs().topk(2,dim=1).values[:,1]>27)&(flat<.0025)&(f>.17)&(f<.83)
        if sel.any():traces.append(torch.stack([l[sel],r[sel],u[sel,5]],1))
    if not traces:return None
    return torch.cat(traces)
def stats(tr):
    if tr is None:return []
    left,right,p=tr.unbind(1)
    # Compare gammas only where their predicted mixing curves differ enough
    # to have power. Distance is always computed in the original RGB space.
    def distances(l,r,p):
        f=torch.linspace(0,1,81,device=l.device).view(1,-1,1)
        vals=[]
        for gm in gams:
            pred=((1-f)*l[:,None].clamp_min(0).pow(gm)+f*r[:,None].clamp_min(0).pow(gm)).pow(1/gm)
            vals.append((pred-p[:,None]).square().sum(2).min(1).values.sqrt())
        return torch.stack(vals,1)
    dif=(right-left)
    opp=(dif.max(1).values>25)&(dif.min(1).values< -25)
    spec=((left+right)*.5 - ((left.square()+right.square())*.5).sqrt())
    orth=spec-(spec*dif).sum(1,keepdim=True)*dif/dif.square().sum(1,keepdim=True)
    strong=orth.square().sum(1).sqrt()>5
    dists=torch.cat([distances(l,r,q) for l,r,q in zip(left.split(2000),right.split(2000),p.split(2000))])
    out=[]
    for sel in [strong, strong&opp, strong&(left.min(1).values>5)&(right.min(1).values>5)]:
        if sel.sum()>0:
            v=dists[sel]
            out.append([len(v),*v.median(0).values.cpu().numpy().round(3)])
        else:out.append([0]*8)
    return out
a=R.targets()[0];print('target',stats(collect(a)))
hs=R.fit_hr(25)
for gamma in [1.,2.,.65]:
    rows=[]
    for h in hs:
        h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        if gamma==1: x=degrade(h)
        else:
            t=R.to_t(h)
            # Calibrate the nonlinear resampling signature using the real
            # generic images and the same transfer curve. Quantize only at LR.
            import torch.nn.functional as F
            t=F.interpolate(t[None].pow(gamma),scale_factor=.5,mode='bicubic',align_corners=False,antialias=True).clamp(0,1)
            k=torch.arange(10,device='cuda')-4.5;k=torch.exp(-.5*(k/.96)**2);k=k/k.sum()
            t=F.conv2d(F.pad(t,(4,4,4,4),'reflect'),(k[:,None]*k).expand(3,1,10,10),stride=2,groups=3)
            x=R.to_img(t[0].clamp(0,1).pow(1/gamma))
        item=collect(x)
        if item is not None:rows.append(item)
    print('reference gamma',gamma,stats(torch.cat(rows)),flush=True)

