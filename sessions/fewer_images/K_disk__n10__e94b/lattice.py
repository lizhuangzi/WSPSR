"""Search smooth-region histograms for a common 8-bit tone-curve fingerprint."""
import numpy as np,torch,torch.nn.functional as F,resolve as R
from degrade import degrade
P=np.arange(1.025,1.801,.0025)
v=np.arange(256.)
loc=255*(v[None,:]/255)**P[:,None]
def build(tau):
 d=(loc[:,:,None]-v[None,None,:])
 if tau==0: h=(abs(d)<.5).sum(1).astype(float)
 else:
  h=np.exp(-.5*(d/tau)**2).sum(1)
 # Remove slow density variation.
 h-=np.stack([np.convolve(a,np.ones(13)/13,'same') for a in h])
 return h
combs=[build(t) for t in (0,.45)]
def get(a):
 x=R.to_t(a)[None]*255
 out=[]
 for size in (3,7):
  d=F.max_pool2d(x,size,1)-(-F.max_pool2d(-x,size,1))
  pad=size//2
  xi=x[:,:,pad:-pad,pad:-pad].round().long()
  for threshold in [1.01,3.01,7.01]:
   m=d<threshold
   hist=torch.bincount(xi[m],minlength=256).cpu().numpy().astype(float)
   sm=np.convolve(hist,np.ones(9)/9,'same')
   out.append(((hist-sm)/np.maximum(sm,12)).clip(-1.2,1.2))
 return np.stack(out)
def assess(name,arr):
 hs=np.stack([get(a) for a in arr]); curves=[]
 for comb in combs:
  c=comb[:,110:244]; c/=np.maximum(np.sqrt((c*c).mean(1,keepdims=True)),.05)
  curves.append(np.einsum('ijk,pk->ijp',hs[:,:,110:244],c)/c.shape[1])
 curves=np.stack(curves,1).mean(1)
 # Aggregate each scene equally and give little weight to highly textured regions.
 for idx in ([0,1,3,4],[0,1,2,3,4,5]):
  sc=curves[:,idx].mean(1);mean=sc.mean(0);j=np.argmax(mean)
  print(name,idx,'gamma',round(P[j],4),'score',round(mean[j],3),'at selected powers',[(p,round(float(mean[np.argmin(abs(P-p))]),3)) for p in (1.15,1.2,1.25,1.3,1.35,1.4,1.5)],'scene at peak',np.round(sc[:,j],2),'split top',np.round([P[np.argmax(v.mean(0))] for v in (sc[::2],sc[1::2])],3))
H=[a[:a.shape[0]//8*8,:a.shape[1]//8*8] for a in R.fit_hr(32)]
assess('real',R.targets());assess('ordinary model',[degrade(h) for h in H])
# Quantize only after averaging. Apply power after resize or before it.
source=open('work/degrade.py').read()
source=source.replace('return filtered[:,0].round().clamp_(0,255).byte().permute(1,2,0).contiguous().cpu().numpy()', 'return filtered[:,0].permute(1,2,0).contiguous().cpu().numpy()')
ns={};exec(source,ns);D=ns['degrade']
for g in (1.25,1.35,1.5):
 q=lambda a:np.rint(a).clip(0,255).astype(np.uint8)
 assess('post '+str(g),[q(255*(D(h).clip(0,255)/255)**g) for h in H])
 if g==1.35:assess('pre '+str(g),[q(D(255*(h.astype(np.float32)/255)**g)) for h in H])

