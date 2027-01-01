import resolve as R
import numpy as np, torch, math
from scipy.optimize import least_squares
from scipy.special import ndtr
import torch.nn.functional as F
x=(R.to_t(R.targets()[0])*255).round()[0].double()
# Smooth-scene fluctuations: remove central window mean then extrapolate the long-lag background
for region in [(0,55,0,510),(0,336,0,510)]:
 r,s,c,d=region
 z=x[r:s,c:d]
 mask=F.max_pool2d(z[None,None],15,1,7)[0,0]<4
 mask[:4]=False;mask[-4:]=False;mask[:,:4]=False;mask[:,-4:]=False
 mu=F.avg_pool2d(F.pad(z[None,None],(9,9,9,9),mode='reflect'),19,1)[0,0]
 print('quantiles local mean',torch.quantile(mu[mask],torch.linspace(0,1,11,device='cuda',dtype=z.dtype)).cpu().numpy())
 for a,b in [(0,1.12),(1.12,2),(0,2)]:
    m=mask&(mu>a)&(mu<b)
    e=z-mu
    print('stationary',a,b,int(m.sum()),'hist',torch.bincount(z[m].long(),minlength=4).cpu().numpy()/m.sum().item())
    print('raw covariance',np.round([float((e*e.roll((dy,dx),(0,1)))[m].mean()) for dy,dx in [(0,0),(0,1),(1,0),(1,1),(1,-1),(1,2),(2,1),(2,2),(0,2),(2,0),(0,3)]],5))
for side,z in [('top',x[:5]),('left',x.T[:5]),('right',x.flip(1).T[:5])]:
 print(side)
 for i in range(5):
    mask=F.max_pool1d(z[i,None,None],9,1,4).flatten()<4
    print(i, int(mask.sum()),float(z[i,mask].mean()),float(z[i,mask].var()))
# Fit directly against interleaved continuous filtered clipped noise, allowing finite support, powers
# Parameter optimization uses analytical covariances then checks quantized realizations.
from scipy.stats import multivariate_normal
from scipy.optimize import minimize
marg=np.array([.018,.838,.144]) # overwritten from floor statistics
z=x[:54]
mask=F.max_pool2d(z[None,None],15,1,7)[0,0]<4
mask[:4]=False;mask[-4:]=False;mask[:,:4]=False;mask[:,-4:]=False
e=z-F.avg_pool2d(F.pad(z[None,None],(9,9,9,9),mode='reflect'),19,1)[0,0]
offsets=[(0,1),(1,0),(1,1),(1,-1),(1,2),(2,1),(2,2),(0,2),(2,0)]
from scipy.stats import norm
prob=float((z[mask]==0).float().mean()),float((z[mask]<=1).float().mean())
sd=1/(norm.ppf(prob[1])-norm.ppf(prob[0]))
mean=.5-sd*norm.ppf(prob[0])
def qcov(rho):
 cuts=(np.arange(4)+.5-mean)/sd
 return sum(multivariate_normal.cdf([a,b],cov=[[1,rho],[rho,1]])-ndtr(a)*ndtr(b) for a in cuts for b in cuts)
bg=np.mean([float((e*e.roll((dy,dx),(0,1)))[mask].mean()) for dy,dx in [(3,0),(3,1),(3,2),(2,-3)]])
from scipy.optimize import brentq
corr=[]
for dy,dx in offsets:
 v=float((e*e.roll((dy,dx),(0,1)))[mask].mean())-bg
 corr.append(brentq(lambda r:qcov(r)-v,-.4,.99))
print('latent Gaussian-equivalent',mean,sd,'correlations',np.round(corr,3))
grid=np.arange(-16,17)
yy,xx=np.meshgrid(grid,grid,indexing='ij')
for shape in ['gauss','gen','line']:
 def kernel(p):
    a,b,ang=p[:3]
    co,si=np.cos(ang),np.sin(ang)
    u,v=xx*co+yy*si, yy*co-xx*si
    if shape=='line':
        k=(ndtr((u+a)/b)-ndtr((u-a)/b))*np.exp(-.5*(v/b)**2)
    else:
        k=np.exp(-.5*((u/a)**2+(v/b)**2)**(1 if shape=='gauss' else p[3]/2))
    return k/k.sum()
 def pred(p):
    k=kernel(p)
    return np.array([(k*np.roll(k,(dy*4,dx*4),(0,1))).sum()/(k*k).sum() for dy,dx in offsets])
 fit=least_squares(lambda p:pred(p)-corr,[3,1,.68]+([2] if shape=='gen' else []),bounds=([.1,.2,.1]+([.6] if shape=='gen' else []),[10,4,1.5]+([8] if shape=='gen' else [])))
 k=kernel(fit.x)
 print(shape,fit.x,'mse',fit.cost,'corr',pred(fit.x),'wn sigma',sd/(np.sum(k*k)*.34085)**.5)

