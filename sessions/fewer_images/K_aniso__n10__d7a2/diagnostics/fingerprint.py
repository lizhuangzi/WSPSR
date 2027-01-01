import numpy as np, torch, cv2, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=180)
T=R.targets()
H=R.fit_hr(30)
from collections import defaultdict
def features(a):
 x=R.to_t(a)[1]*255; out=[]
 for y in [x,x.T]:
  s=y.unfold(-1,12,1)
  d=s.diff(dim=-1); c=s[...,-2:].mean(-1)-s[...,:2].mean(-1)
  a=((d.abs().argmax(-1)==5)&(c.abs()>40)&(s[...,:3].amax(-1)-s[...,:3].amin(-1)<.07*c.abs())&(s[...,-3:].amax(-1)-s[...,-3:].amin(-1)<.07*c.abs()))
  s=s[a]; c=c[a]
  s=torch.where(c[:,None]<0,s.flip([-1]),s)
  v=(s-s[:,:2].mean(1,keepdim=True))/c.abs()[:,None]
  if len(v)>8:
   sharp=v[:,6]-v[:,5]
   q=torch.quantile(sharp,torch.tensor([.5,.8,.95,.99],device='cuda'))
   sharpv=v[sharp>=q[1]]
   m=v.median(0).values
   out.append(torch.cat([q,sharpv.median(0).values[3:9],m[3:9],torch.tensor([len(s)],device='cuda')]))
 if out:return torch.stack(out).mean(0).cpu().numpy()
 return np.full(17,np.nan)
def stats(arr):
 vals=np.array([features(a) for a in arr])
 return np.nanmedian(vals,axis=0),vals
ts,rows=stats(T);print('target',ts,'rows',rows)
K=torch.arange(-8,9,device='cuda').float()
def make(h,k):
 x=R.to_t(h)[None]
 if k=='bic':return R.bicubic(h)
 if k=='lanc':return cv2.resize(h,(h.shape[1]//4,h.shape[0]//4),interpolation=cv2.INTER_LANCZOS4)
 if k=='box':return R.to_img(F.avg_pool2d(x,4,4)[0])
 if k=='tri':return R.to_img(F.interpolate(x,scale_factor=.25,mode='bilinear',antialias=True,align_corners=False)[0])
 z=torch.exp(-.5*((K+.5)/float(k))**2);z=z/z.sum()
 z=(z[:,None]*z).expand(3,1,-1,-1)
 return R.to_img(F.conv2d(F.pad(x,(7,9,7,9),mode='reflect'),z,stride=4,groups=3)[0])
for k in ['bic','box','tri','lanc',1.,1.5,2.,2.5]:
 a=[make(h,k) for h in H]
 print(k,stats(a)[0])
# Hist of nearly constant areas across 10 vs normals - recover point transform/grid by pooling patches
for dataset in [T,[R.bicubic(h) for h in H]]:
 sums=torch.zeros((3,256),device='cuda')
 for a in dataset:
  x=torch.from_numpy(a).cuda().permute(2,0,1)[None].float()
  ran=F.max_pool2d(x,3,1)-(-F.max_pool2d(-x,3,1));z=x[:,:,1:-1,1:-1]
  for i,v in enumerate([0,1,3]):
   sums[i]+=torch.bincount(z[ran<=v].long(),minlength=256)
 print('flat exact',sums[0].long().cpu().numpy())
 print('flat smooth',sums[2].long().cpu().numpy())

