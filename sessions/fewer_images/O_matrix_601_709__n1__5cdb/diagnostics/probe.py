import torch, numpy as np, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=180)
t=R.targets()[0]
print('shape',t.shape)
a=R.to_t(t)*255
for j in range(3):
 h=a[j].long().bincount(minlength=256) if a[j].ndim==1 else torch.bincount(a[j].reshape(-1).round().long(),minlength=256)
 print('hist',j,h.cpu().numpy())
# grid periodicity and intensity dependent noise residuals
for ax in [1,2]:
 d=a.diff(dim=ax).abs().transpose(ax,-1)
 print('diff by phase',ax,torch.stack([d[...,i::8].mean((1,2)) for i in range(8)]).cpu().numpy())
hp=a-F.avg_pool2d(F.pad(a[None],(1,1,1,1),mode='reflect'),3,1)[0]
blocks=F.unfold(hp[None],8,stride=8).reshape(3,64,-1)
v=blocks.std(1)
for q in [.01,.05,.1,.25,.5,.75,.95]:
 print('block residual sd q',q,torch.quantile(v,q,dim=1).cpu().numpy())
print('examples',t[10:17,10:17,0])
hrs=R.fit_hr(28)
print('sizes', [h.shape[:2] for h in hrs])
b=R.profile([R.bicubic(h) for h in hrs])
for k, val in R._one(t).items():
 print(k,round(val,3),'bicubic (10,50,90%)',np.quantile(b[k],[.1,.5,.9]))
print(torch.cuda.get_device_name())
