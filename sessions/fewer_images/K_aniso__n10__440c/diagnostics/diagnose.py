import resolve as R
import torch, numpy as np
from torch.nn import functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=145)
ts=R.targets()
hs=R.fit_hr(30)
bs=[R.bicubic(h) for h in hs]
print([(a.shape,b.shape) for a,b in zip(hs,ts)])
t,b=R.profile(ts),R.profile(bs)
for k in t: print(k,t[k].round(2),b[k].mean().round(2),b[k].std().round(2))
for im in ts:
 x=R.to_t(im)*255
 hist=torch.stack([v.round().int().flatten().bincount(minlength=256) for v in x])
 print('range/missing',[(h.nonzero().min().item(),h.nonzero().max().item(),(h==0).nonzero().flatten().tolist()[:35]) for h in hist])
 y=torch.einsum('chw,c->hw',x,torch.tensor([.299,.587,.114],device='cuda'))
 d=y[:,1:]-y[:,:-1]
 print('period8', [round(d[:,i::8].abs().mean().item(),2) for i in range(8)])
 print('RGBmean',x.mean((1,2)).tolist())

