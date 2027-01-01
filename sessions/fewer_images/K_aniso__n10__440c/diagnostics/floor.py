import torch, numpy as np, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=165)
for n,img in enumerate(R.targets()):
 x=(R.to_t(img)*255).round()
 def pool(z): return F.avg_pool2d(z,9,1)
 m=pool(x); std=(pool(x*x)-m*m).clamp_min(0).sqrt()
 print('image',n)
 for ch in range(3):
  z=x[ch,4:-4,4:-4]; mn=m[ch]; sd=std[ch]
  for lim in [1.,3.]:
   k=mn<lim
   if k.sum()>30: print('black',ch,lim,int(k.sum()),z[k].long().bincount(minlength=6)[:6].tolist())
 def diff(z,ax):
  if ax: z=z.T
  d=z[:,2:]-2*z[:,1:-1]+z[:,:-2]
  return d
 # noise floor estimator from smallest directional second difference RMS, sorted on nonoverlapping blocks
 z=x.unfold(1,12,12).unfold(2,12,12).reshape(-1,12,12)
 bright=z.mean((-1,-2))
 diag=(z[:,1:,1:]-z[:,1:,:-1]-z[:,:-1,1:]+z[:,:-1,:-1])
 v=diag.square().mean((-1,-2)).sqrt()/2
 for lo,hi in [(0,3),(3,16),(16,64),(64,128),(128,200),(200,256)]:
  k=(bright>=lo)&(bright<hi)
  if k.sum()>8: print(lo,torch.quantile(v[k],torch.tensor([.01,.05,.2,.5],device='cuda')).cpu().numpy(),end=' // ')
 print()

