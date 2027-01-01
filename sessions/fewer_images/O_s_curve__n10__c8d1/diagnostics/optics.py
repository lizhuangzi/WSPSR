import resolve as R, torch,numpy as np
import torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=200)
def examine(images):
    allrows=[]
    for im in images:
        p=R.to_t(im).mul_(255).unfold(1,12,6).unfold(2,12,6).reshape(-1,12,12)
        x=torch.arange(12,device='cuda')+.5
        M=torch.cos(torch.pi/12*x[None,:]*torch.arange(12,device='cuda')[:,None])*(2/12)**.5
        M[0]/=2**.5
        d=M@p@M.T
        freq=(x[:,None]-.5).square()+(x-.5).square()
        def band(a,b):
            return d[:,(freq>=a*a)&(freq<b*b)].square().mean(1).sqrt()
        # lower-band variation independent of quantization-scale high frequency
        v=torch.stack([d[:,0,0]/12,band(1,3),band(3,5),band(5,8),band(8,11),band(11,13),band(13,20)],1)
        allrows.append(v)
        fg=v[(v[:,0]>25)&(v[:,0]<225)]
        cut=fg[:,2].quantile(.05)
        flat=fg[fg[:,2]<=cut]
        print('flat',flat.median(0).values.cpu().numpy(),end=' | ')
    print()
    v=torch.cat(allrows)
    for a in range(0,256,8):
        sub=v[(v[:,0]>=a)&(v[:,0]<a+8)]
        if not len(sub):continue
        low=sub[:,2].quantile(.075)
        ss=sub[sub[:,2]<=low]
        print(a,ss.median(0).values.cpu().numpy(),end=' | ')
        if a%24==16: print()
    print()
print('target');examine(R.targets())
h=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for h in R.fit_hr()[:16]]
print('model');examine([degrade(x) for x in h]);print('bicubic');examine([R.bicubic(x) for x in h])


import resolve as R, numpy as np, torch
import torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=3,suppress=True)
def profiles(ims,inv):
    allv=[]
    for im in ims:
        x=R.to_t(im)
        if inv:x=torch.sigmoid((torch.logit(x)+.18)/1.7)
        p=x.unfold(1,11,3).unfold(2,11,3).reshape(-1,11,11)
        xx,yy=torch.meshgrid(torch.arange(-5,6,device='cuda'),torch.arange(-5,6,device='cuda'),indexing='xy')
        for q in p.split(4096):
            dx=(q[:,2:-2,3:-1]-q[:,2:-2,1:-3])*.5
            dy=(q[:,3:-1,2:-2]-q[:,1:-3,2:-2])*.5
            A=dx.square().sum((1,2));B=dy.square().sum((1,2));C=(dx*dy).sum((1,2))
            use=(A+B>.04)&(((A-B).square()+4*C.square())>.92*(A+B).square())
            if not use.any():continue
            q=q[use];angle=.5*torch.atan2(2*C[use],(A-B)[use])
            t=angle.cos()[:,None,None]*xx+angle.sin()[:,None,None]*yy
            w=(xx.square()+yy.square()<=25)
            lo=(t<-2.8)&w;hi=(t>2.8)&w
            a=(q*lo).sum((1,2))/lo.sum((1,2));b=(q*hi).sum((1,2))/hi.sum((1,2))
            ok=(a-b).abs()>.16
            q=(q[ok]-a[ok,None,None])/(b-a)[ok,None,None];t=t[ok]
            if not len(t):continue
            # fit displacement and width by Gauss-Newton
            mu=torch.zeros_like(t[:,:1,:1]);s=torch.full_like(mu,.8)
            for _ in range(8):
                z=(t-mu)/s
                f=.5*(1+torch.erf(z*.70710678))
                d=-.39894228/s*torch.exp(-.5*z.square())*w
                ds=d*z
                err=(q-f)*w
                aa=d.square().sum((1,2),keepdim=True)+1e-5
                ab=(d*ds).sum((1,2),keepdim=True)
                bb=ds.square().sum((1,2),keepdim=True)+1e-5
                da=(d*err).sum((1,2),keepdim=True);db=(ds*err).sum((1,2),keepdim=True)
                den=aa*bb-ab.square()
                mu+=(da*bb-db*ab).div(den).clamp(-.4,.4)
                s=(s+(db*aa-da*ab).div(den).clamp(-.2,.2)).clamp(.12,4)
            err=(((q-.5*(1+torch.erf((t-mu)/s*.70710678))).square()*w).sum((1,2))/w.sum()).sqrt()
            keep=(err<.040)&(mu.flatten().abs()<1.6)
            allv.append(torch.stack([s.flatten()[keep],err[keep]],1))
    v=torch.cat(allv)
    print('count',len(v),'width quantiles',torch.quantile(v[:,0],torch.tensor([.01,.05,.1,.2,.5,.8],device='cuda')).cpu().numpy(),flush=True)
hr=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for h in R.fit_hr()[:25]]
for name,ims,inv in [('target',R.targets(),True),('model',[degrade(h) for h in hr],True),('bicubic',[R.bicubic(h) for h in hr],False)]:
    print(name);profiles(ims,inv)


