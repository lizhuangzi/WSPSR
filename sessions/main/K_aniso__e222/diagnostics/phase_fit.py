import numpy as np
import torch, torch.nn.functional as F
import resolve as R
D="cuda"
def gray(a):
    return (R.to_t(a)*torch.tensor([.299,.587,.114],device=D)[:,None,None]).sum(0)
def params(a):
    # Compute boundary signatures separately for opposing sides.
    ans=[]
    for v in (a,a.T):
        side=[]
        for u in (v,v.flip([0])):
            s=u[:15]
            s=s[:,1:-1]-.5*(s[:,:-2]+s[:,2:])
            p=s.unfold(1,36,18).permute(1,0,2)
            stats=[]
            for lag in (1,2):
                m=p[:,:-lag]
                n=p[:,lag:]
                noise=.00003
                var0=m.square().mean(2);var1=n.square().mean(2)
                cov=(m*n).mean(2)
                corr=cov/((var0+noise)*(var1+noise)).sqrt()
                # Ratio of tangential detail and dissimilarity across the border.
                d=(m-n).square().mean(2)
                e=(d+noise).log()
                stats.extend([float((v0[:,0]-v0[:,3:9].mean(1)).clamp(-1.8,1.8).mean()) for v0 in (corr,e)])
            v0=(p.square().mean(2)+.00003).log()
            stats.append(float((v0[:,0]-v0[:,3:9].mean(1)).clamp(-1.8,1.8).mean()))
            side.append(np.array(stats))
        ans.append(np.stack(side))
    return np.stack(ans)
def synth(x,off,mode):
    t=torch.arange(16,device=D)-7.5-off
    yy,xx=torch.meshgrid(t,t,indexing='ij')
    sx,sy,rho=1.94,1.55,.30
    k=torch.exp(-.5*((xx/sx)**2+(yy/sy)**2-2*rho*xx*yy/(sx*sy))/(1-rho*rho))
    z=F.conv2d(F.pad(x[None,None],(6,6,6,6),mode=mode),(k/k.sum())[None,None],stride=4)[0,0]
    return (z*255).round()/255
def fit():
    t=np.stack([params(gray(im)) for im in R.targets()])
    xs=[gray(im) for im in R.fit_hr(38)]
    def summary(a):
        # Anti-symmetric component is most informative for a grid phase.
        return a[:,:,0]-a[:,:,1]
    T=summary(t)
    opts=[]
    for mode in ('reflect','replicate'):
        for off in (-1.5,-.75,-.25,0.,.25,.5,.75,1.5):
            b=np.array([params(synth(x,off,mode)) for x in xs])
            B=summary(b)
            delta=T.mean(0)-B.mean(0)
            se=np.sqrt(T.var(0)/len(t)+B.var(0)/len(b)+.012**2)
            z=delta/se
            z2=(t.mean(0)-b.mean(0))/(t.var(0)/len(t)+b.var(0)/len(b)+.018**2)**.5
            loss=np.mean(np.sqrt(1+z*z)-1)+.30*np.mean(np.sqrt(1+z2*z2)-1)
            # Treat the similar features as correlated. A weak prior shrinks the estimated offset.
            loss+=.12*abs(off)
            opts.append((loss,mode,off))
            print('phase',mode,off,round(loss,3),'axis errors',np.round((z*z).mean(1)**.5,2),flush=True)
    opts.sort()
    p=opts[0]
    # Allow a subpixel adjustment only if centered sampling is measurably worse.
    center=min(v for v in opts if v[2]==0)
    if center[0]-p[0]<.16:
        p=center
    _,mode,off=p
    off=float(np.clip(off,-.5,.5))
    print('phase selected',mode,off,flush=True)
    return mode,off

if __name__ == "__main__":
    fit()

