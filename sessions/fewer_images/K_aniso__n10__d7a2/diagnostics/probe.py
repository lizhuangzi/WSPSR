import numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=180)
T=R.targets()
H=R.fit_hr(24)
B=[R.bicubic(h) for h in H]
print('device',torch.cuda.get_device_name(),[(a.shape[:2]) for a in T], [a.shape[:2] for a in H])
t,b=R.profile(T),R.profile(B)
for k in t:
 print(k, t[k], 'bic', round(b[k].mean(),3), round(b[k].std(),3))
for n,a in enumerate(T):
 x=R.to_t(a)*255
 hist=torch.stack([torch.bincount(c.round().long().flatten(),minlength=256) for c in x])
 print(n,'ranges',x.amin((1,2)).tolist(),x.amax((1,2)).tolist(),'holes',torch.where(hist.sum(0)==0)[0].tolist()[:80])
 gray=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
 dx=gray.diff(dim=1);dy=gray.diff(dim=0)
 print('diff mod8 x,y',np.array([float(dx[:,i::8].abs().mean()) for i in range(8)]),np.array([float(dy[i::8].abs().mean()) for i in range(8)]))
print('hist sum',torch.stack([torch.bincount(torch.from_numpy(a).cuda().flatten().long(),minlength=256) for a in T]).sum(0).cpu().numpy())
