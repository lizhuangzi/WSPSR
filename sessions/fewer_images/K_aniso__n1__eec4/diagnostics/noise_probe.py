import resolve as R, torch,numpy as np
import torch.nn.functional as F
torch.set_printoptions(precision=4,sci_mode=False,linewidth=160)
x=R.to_t(R.targets()[0])*255
# patch lattice: find smooth dark red sky tiles, examine covariance and level counts
for i,z in enumerate(F.unfold(x[None],16,stride=16)[0].T.reshape(-1,3,16,16).transpose(0,1)):
 pass
patch=F.unfold(x[None],16,stride=16)[0].T.reshape(-1,3,16,16)
mean=patch.mean((2,3))
print('min noise area')
sel=(mean[:,0]<1.5)&(patch[:,0].amax((1,2))<=5)
for j in range(3):
 for mask in [sel,sel&(mean[:,2]>170),sel&(mean[:,2]<90)]:
  p=patch[mask,j]
  # detrend linear plane
  v=torch.arange(16,device='cuda').float()-7.5
  d=p-p.mean((1,2),keepdim=True)
  d=d-(d*v).mean((1,2),keepdim=True)/v.square().mean()*v-(d*v[:,None]).mean((1,2),keepdim=True)/v.square().mean()*v[:,None]
  print('channel',j,'patches',len(p),'means',p.mean().item(),'var', d.square().mean().item(),'auto',[[round(float((d[:,3:-3,3:-3]*d[:,3+y:13+y,3+u:13+u]).mean()/d[:,3:-3,3:-3].square().mean()),3) for u in range(4)] for y in range(4)])
  if j==0:
   print('hist',p.int().flatten().long().bincount().tolist())
   for axis in [1,2]:
    print('phase',d.diff(dim=axis).square().transpose(1,axis).mean((0,2)))
# downscale and derivative estimates from pure white-noise input
for typ in ['area','torchbi','gauss15','gauss20','gauss23','gauss25','gauss30','gauss35']:
 a=torch.randn(1,1,1536,2040,device='cuda').clamp_min(0)
 if typ=='area': out=F.avg_pool2d(a,4)
 elif typ=='torchbi':out=F.interpolate(a,scale_factor=.25,mode='bicubic',antialias=True,align_corners=False)
 else:
  std=float(typ[5:])/10
  k=torch.arange(-10,11,device='cuda')-.5
  w=(-.5*(k/std)**2).exp();w=w/w.sum()
  out=F.conv2d(a,(w[:,None]*w)[None,None],stride=4)
 o=out[0,0];print(typ,'rSD',float(o.std()/o.mean()),'cov',float(((o-o.mean())[1:,:]*(o-o.mean())[:-1,:]).mean()/o.var()))
# diagnose channel-wise pixel shifts from high-frequency cross spectrum in neutral edges vs global
for y0,y1,x0,x1 in [(48,336,0,510),(170,336,159,343),(50,150,185,324)]:
 p=x[:,y0:y1,x0:x1]
 d=p-F.avg_pool2d(F.pad(p[None],(1,1,1,1),mode='reflect'),3,1)[0]
 for j in [0,2]:
  print('corrshift',j,[[round(float((d[1,2:-2,2:-2]*d[j,2+dy:d.shape[1]-2+dy,2+dx:d.shape[2]-2+dx]).mean()/(d[j].std()*d[1].std())),3) for dx in [-1,0,1]] for dy in [-1,0,1]])

