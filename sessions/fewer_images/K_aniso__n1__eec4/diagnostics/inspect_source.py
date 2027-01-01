import resolve as R
import torch, numpy as np, cv2, os
import torch.nn.functional as F
from time import time
a=R.targets()[0]
hrs=R.fit_hr()
print('device',torch.cuda.get_device_name(),'target',a.shape,'HR', [h.shape[:2] for h in hrs])
x=R.to_t(a)*255
print('hist:')
for row in x:
 h=row.round().long().bincount() if row.ndim==1 else row.flatten().round().long().bincount(minlength=256)
 print('missing',torch.where(h==0)[0].tolist(),'extremes',h[:24].tolist(),h[-24:].tolist())
print('sample',a[a.shape[0]//2,a.shape[1]//2:a.shape[1]//2+12].tolist())
def more(x):
 y=torch.einsum('c,chw->hw',torch.tensor([.299,.587,.114],device='cuda'),x)[None]
 c=torch.cat((y,x[:1]-y,x[2:]-y))
 for z in c:
  for axis in (0,1):
   d=z.diff(dim=axis).abs().movedim(axis,0)
   print('period8',np.round([float(d[i::8].mean()) for i in range(8)],2),end=' ')
  print()
 for z in (x,y):
  d=(z[:,1:,1:]-z[:,:-1,1:]-z[:,1:,:-1]+z[:,:-1,:-1])
  flat=F.avg_pool2d(d.square()[None],8,4)[0].sqrt().flatten(1)
  print('flat percentiles',torch.quantile(flat,torch.tensor([0.,.05,.1,.25,.5,.9],device='cuda'),dim=1).T.tolist())
more(x)
p=R.profile([R.bicubic(h) for h in hrs[:35]])
t=R._one(a)
for k,v in p.items(): print(k, round(t[k],3),np.round(np.percentile(v,[10,50,90]),3))

