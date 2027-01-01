"""Estimate a power curve from independent collections of scene-level descriptors."""
import numpy as np,torch,torch.nn.functional as F,resolve as R
from degrade import degrade
np.set_printoptions(precision=2,linewidth=165,suppress=True)
def features(a):
 x=R.to_t(a);y=(x*x.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
 p=torch.tensor([.01,.05,.10,.25,.50,.75,.90,.95,.99,.999],device='cuda')
 q=torch.quantile(y.flatten()[::7],p)
 # intensity-independent contrasts profiled by *within-image* rank.
 g=(y-F.avg_pool2d(F.pad(y[None,None],(1,1,1,1),'reflect'),3,1)[0,0]).abs()
 mi=x.amin(0);ma=x.amax(0)
 sat=(ma-mi)/(ma+.005)
 out=list(q.cpu().numpy())
 for z in (g,sat):
  vals=torch.stack([z[(y>=lo)&(y<=hi)].mean() for lo,hi in zip(q[[0,2,3,4,5]],q[[2,3,4,5,8]])])
  # Divide fine contrast in shadows/highlights by the middle to remove scene contrast.
  if z is g: vals=(vals+.00025).log()-torch.log(vals[2]+.00025)
  out+=list(vals.cpu().numpy())
 return out
hs=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for h in R.fit_hr(38)]
base=[degrade(h) for h in hs];target=np.array([features(a) for a in R.targets()])
ps=np.arange(.8,1.61,.05)
m=np.array([[features(np.rint(255*(a.astype(np.float32)/255)**p).astype('uint8')) for a in base] for p in ps])
def fit(A,T,cols):
 A=A[:,:,cols];T=T[:,cols];avg=A.mean(1)
 sd=np.maximum((A[4].var(0)+T.var(0))**.5,1e-5)
 # fixed covariance (natural variation around identity); shrink correlations.
 V=.5*(np.cov((A[4]/sd).T,ndmin=2) if False else np.atleast_2d(np.cov((A[4]/sd).T)))
 V+=.5*np.atleast_2d(np.cov((T/sd).T))
 V=.75*V+.25*np.diag(V.diagonal()+.001)
 d=(T.mean(0)-avg)/sd
 cost=np.einsum('pi,ij,pj->p',d,np.linalg.inv(V),d)
 return ps[cost.argmin()],cost
for name,cols in [('quantiles',[0,2,4,6,8,9]),('relative contrast',[10,11,13,14]),('saturation',[15,16,17,18,19]),('all',[0,2,4,6,8,9,10,11,13,14,15,16,17,18,19])]:
 p,c=fit(m,target,cols);rng=np.random.RandomState(71)
 # Scene bootstrap and empirical calibration on 10 generic images.
 boot=[fit(m[:,rng.randint(38,size=38)],target[rng.randint(10,size=10)],cols)[0] for _ in range(300)]
 control=[]
 for _ in range(180):
  idx=rng.permutation(38);control.append(fit(m[:,idx[10:]],m[4,idx[:10]],cols)[0])
 print(name,'opt',p,'target bootstrap',np.quantile(boot,[.1,.5,.9]),'identity controls',np.quantile(control,[.1,.5,.9]),'cost',np.round(c,3))
print('avg target',target.mean(0),'identity',m[4].mean(0),'1.30',m[10].mean(0))

