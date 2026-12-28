import resolve as R, numpy as np, torch as T
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=150)
D='cuda'
u=T.arange(-10,11,device=D)
v,u=T.meshgrid(u,u,indexing='ij')
def make(h,dx,dy,cx,cy,sigma=.95,weight=.3):
    def g(x,y):
        k=T.exp(-((u-x)**2+(v-y)**2)/(2*sigma**2))
        return k/k.sum()
    k=(1-weight)*g(cx,cy)+weight*g(cx+dx,cy+dy)
    x=F.pad(h[None,None],(10,10,10,10),'reflect')
    return F.conv2d(x,k[None,None],stride=4)[0,0]
def lum(h):
    x=R.to_t(h)*255
    return .299*x[0]+.587*x[1]+.114*x[2]
def features(y):
    # Exponential bias toward strong, isolated gradients, normalized within each scene.
    tail=[]
    for a,b in [(0,1),(1,0),(1,1),(1,-1)]:
        d=(y-T.roll(y,(a,b),(0,1)))[4:-4,4:-4]
        scale=T.quantile(d.abs().reshape(-1),.97).clamp_min(1.)
        d=(d/scale).clamp(-3,3)
        for m,n in [(1,1),(1,0),(0,1),(1,-1)]:
            s=T.roll(d,(m,n),(0,1))[2:-2,2:-2]; t=d[2:-2,2:-2]
            tail.append(((s*t*(s**2-t**2)).mean()/d.pow(4).mean().clamp_min(1e-10)).item())
    ext=[]
    for z in [y,y.flip([1]),y.T,y.T.flip([1])]:
        # Compare differences on the outer boundary with one to six pixels inward.
        d=(z[8:-8,1:10]-z[8:-8,:9])
        fac=d[:,3:].abs().mean().clamp_min(.3)
        ext.extend((d.abs().mean(0)[:3]/fac).cpu().tolist())
    return tail,ext
def group(ims):
    a,b=map(np.array, zip(*[features(x) for x in ims]))
    return a,b
ts=R.targets()
aa,bb=group([lum(i) for i in ts])
print('target asymmetry',aa.mean(0),'SE',aa.std(0)/np.sqrt(len(ts)))
print('target edge ratios mean',bb.mean(0),'median',np.median(bb,0),'SE',bb.std(0)/np.sqrt(len(ts)))
print('target individual border',np.round(bb[:,::3],2))
hrs=[lum(i) for i in R.fit_hr(32)]
best=[]
for sign in [1,-1]:
    for cx,cy in [(-1,-1),(0,0),(.5,.5),(1,1),(1.5,1.5),(2,2),(3,3),(4,4),(1,2),(2,1),(1.5-sign*1.35,1.5-sign*1.08)]:
        c,d=group([make(h,sign*4.55,sign*3.72,cx,cy).round() for h in hrs])
        score=np.mean(((np.median(d,0)-np.median(bb,0))/np.maximum(bb.std(0)/4,.05))**2)
        print('candidate',sign,cx,cy,'asym',np.round(c.mean(0)[:8],3),'border med',np.round(np.median(d,0)[::3],2),'fit',round(score,3),flush=True)
        best.append((score,sign,cx,cy))
print('best border',sorted(best)[:5])
