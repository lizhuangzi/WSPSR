import numpy as np, torch, math
import torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def desc(a):
 # side descriptors of first difference, normalized against statistics a few samples inside.
 out=[]
 for x in [a,a.flip([-1]),a.transpose(-1,-2),a.transpose(-1,-2).flip([-1])]:
  X=x[:,:,:,:14]
  dx=X.diff(dim=-1)
  dy=(X[:,:,2:]-X[:,:,:-2])*.5
  scale=dx.square().mean(-1,keepdim=True)
  scale=F.avg_pool2d(scale,(7,1),1)[:,:,0:,0].clamp_min(8)
  d=dx[:,:,3:-3];ys=dy[:,:,2:-2]
  v=scale.sqrt()
  ds=[]
  for band in [(0,1),(1,2),(3,7)]:
   sl=slice(*band)
   # robustly normalized variance, covariance with neighboring diff
   p=d[:,:,:,sl]/v[...,None]
   q=d[:,:,:,band[0]+1:band[1]+1]/v[...,None]
   r=ys[:,:,:,sl]/v[...,None]
   ds += [p.abs().clamp_max(3).mean((1,2,3)),(p*q).clamp(-3,3).mean((1,2,3)),r.abs().clamp_max(3).mean((1,2,3))]
  ds=torch.stack(ds,1)
  out.append(torch.cat([ds[:,:3]/ds[:,6:].clamp_min(.02),ds[:,3:6]/ds[:,6:].clamp_min(.02)],1))
 return torch.stack(out,1)
H=[R.to_t(h)*255 for h in R.fit_hr(32)]
T=[R.to_t(a)[None]*255 for a in R.targets()]
t=torch.cat([desc(a) for a in T]).cpu().numpy();print('target mean',t.mean(0),'stderr',t.std(0)/3,'indiv d0',t[:,:,0])
def kern(ax,ay,theta):
 x=torch.arange(-10,11,device='cuda');y=x[:,None]
 u=x*math.cos(theta)+y*math.sin(theta);v=y*math.cos(theta)-x*math.sin(theta)
 k=(-(u/ax)**2*.5-(v/ay)**2*.5).exp();return (k/k.sum())[None,None].repeat(3,1,1,1)
def synth(hr,phase,k):
 return F.conv2d(F.pad(hr,(10,10,10,10),mode='reflect')[:,:,phase:,phase:],k,stride=4,groups=3).round()
rng=np.random.RandomState(29)
for ax,ay in [(1.8,.95),(2.,1.25)]:
 k=kern(ax,ay,.38)
 r=[[] for _ in range(4)]
 for b in range(32):
  xs=[]
  for i in range(18):
   a=H[rng.randint(len(H))];y=rng.randint(a.shape[1]-256);x=rng.randint(a.shape[2]-256);p=a[:,y:y+256,x:x+256]
   if rng.rand()<.5:p=p.transpose(1,2)
   xs.append(p)
  hr=torch.stack(xs)
  for phase in range(4):
   r[phase].append(desc(synth(hr,phase,k)))
 for phase in range(4):
  v=torch.cat(r[phase]).mean(0).cpu().numpy();print('phase',ax,ay,phase,v)

