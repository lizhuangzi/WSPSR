"""Examine edge polarity across contrasts before adding a nonlinear mixing step."""
import torch as T, numpy as np, resolve as R
import torch.nn.functional as F
import sys
sys.path.insert(0,'work')
from degrade import _footprint
D='cuda'
def desc(im):
    x=R.to_t(im)
    y=.299*x[0]+.587*x[1]+.114*x[2]
    out=[]
    for dy,dx in [(1,1),(0,1),(1,0)]:
        d=(y-T.roll(y,(dy,dx),(0,1)))[4:-4,4:-4]
        a,b=d[1:,1:],d[:-1,:-1]
        for floor,ceil in ((.035,.10),(.10,.22),(.22,.42),(.42,1)):
            terms=[]
            for sign in (-1,1):
                u,v=(a*sign).clamp_min(0),(b*sign).clamp_min(0)
                height=u+v
                mask=(height>floor)&(height<=ceil)
                # Normalizing each edge avoids a few large jumps setting the statistic.
                z=2*u*v*(v.square()-u.square())/(height.pow(4)+1e-12)
                terms.append(z[mask].mean().item() if mask.sum()>=40 else np.nan)
            out.append(terms[1]-terms[0])
    return out
def model(im,gam):
    k=_footprint(D)
    x=R.to_t(im).pow(gam)[:,None]
    return R.to_img(F.conv2d(F.pad(x,(9,9,9,9),'reflect'),k,stride=4)[:,0].clamp_min(0).pow(1/gam))
obs=np.array([desc(i) for i in R.targets()])
hrs=R.fit_hr(32)
pred=[]
grid=[.75,1.,1.25,1.5,1.75,2.,2.2]
for g in grid:
    r=[]
    for h in hrs:
        h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        r.append(np.nanmean([desc(model(h,g)),desc(model(np.ascontiguousarray(h[::-1,::-1]),g))],axis=0))
    pred.append(r)
p=np.array(pred)
def obj(a,b):
    # Per-feature mean differences standardized by variation across images.
    mean=np.nanmean(a,axis=0)
    sd=np.maximum(.0015,np.nanstd(a,axis=0)/np.sqrt(np.isfinite(a).sum(0))+
                  np.nanstd(b[1],axis=0)/np.sqrt(np.isfinite(b[1]).sum(0)))
    return np.nanmean(((np.nanmean(b,axis=1)-mean)/sd)**2,axis=1)
print('exponents',grid,'full discrepancy',np.round(obj(obs,p),3))
rs=np.random.RandomState(77)
wins=[]
for i in range(600):
    v=obj(obs[rs.randint(20,size=20)],p[:,rs.randint(len(hrs),size=len(hrs))])
    wins.append(grid[v.argmin()])
print('image bootstrap exponent 10/50/90 percentiles',np.percentile(wins,[10,50,90]))
for a in (0,1):
    print('target half',a,np.round(obj(obs[a::2],p[:,a::2]),3))
