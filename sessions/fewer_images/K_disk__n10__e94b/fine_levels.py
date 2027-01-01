import numpy as np, torch, torch.nn.functional as F, resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=190)
P=np.arange(1.04,1.651,.001)
V=np.arange(256.); ep=255*(V[None,:]/255)**P[:,None]
cb=(abs(ep[:,:,None]-V[None,None,:])<.5).sum(1).astype(float)
# response after modest sub-code variability
cb+=np.exp(-.5*((ep[:,:,None]-V[None,None,:])/.42)**2).sum(1)
def high(x):
 return x-np.apply_along_axis(lambda v:np.convolve(v,np.ones(9)/9,'same'),-1,x)
cb=high(cb)
def signature(a):
 x=R.to_t(a)[None]*255
 N=[];D=[]
 for sz in [3,5]:
  rr=F.max_pool2d(x,sz,1)+F.max_pool2d(-x,sz,1)
  pd=sz//2;z=x[:,:,pd:-pd,pd:-pd].round().long()
  whole=torch.bincount(z[rr<=8.01],minlength=256).cpu().numpy()
  # A gamma-induced lattice affects long flat runs and conditional variance.
  for lo in [.01,1.01,2.01,4.01]:
   h=torch.bincount(z[rr<=lo],minlength=256).cpu().numpy()
   N.append(h);D.append(whole)
 return np.stack(N),np.stack(D)
def evaluate(imgs,name):
 pairs=[signature(a) for a in imgs];nh,dh=[np.stack(v) for v in zip(*pairs)]
 # Gamma maps from disjoint intensity ranges: equalize smooth means and cap
 # contributions from a single repeated color or an empty bin.
 for lo,hi in [(8,68),(68,128),(128,192),(192,246),(8,246)]:
  sl=slice(lo,hi); b=cb[:,sl]
  sc=[]
  for n,d in zip(nh,dh):
   mu=np.apply_along_axis(lambda v:np.convolve(v,np.ones(9)/9,'same'),1,n)
   # frequency per bin, using a sublinear count weight to tolerate untextured skies
   x=(n-mu)/np.maximum(mu,6)**.67
   x=np.clip(x,-4,4)
   sc.append((x[:,sl]@b.T/(np.linalg.norm(b,axis=1)+1e-6)).mean(0))
  sc=np.asarray(sc)
  s=sc.mean(0); j=s.argmax(); sig=(s-np.median(s))/(np.std(s)+1e-8)
  order=np.argsort(s)[::-1];top=[]
  for z in order:
   if all(abs(P[z]-t[0])>.009 for t in top):top.append((P[z],sig[z]))
   if len(top)==4:break
  print(name,lo,hi,'peaks',np.round(top,3).tolist(),'z1.3',round(sig[np.argmin(abs(P-1.3))],2),'splits',P[sc[::2].mean(0).argmax()],P[sc[1::2].mean(0).argmax()])
H=[a[:a.shape[0]//8*8,:a.shape[1]//8*8] for a in R.fit_hr(32)]
ns={};s=open('work/degrade.py').read().replace('return filtered[:,0].round().clamp_(0,255).byte().permute(1,2,0).contiguous().cpu().numpy()', 'return filtered[:,0].permute(1,2,0).contiguous().cpu().numpy()');exec(s,ns);D=ns['degrade']
evaluate(R.targets(),'target')
for p in (1.,1.3):evaluate([np.rint(255*(D(h).clip(0,255)/255)**p).astype('uint8') for h in H],str(p))

