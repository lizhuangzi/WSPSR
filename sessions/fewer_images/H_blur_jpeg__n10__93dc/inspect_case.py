import numpy as np, torch, resolve as R
from torch.nn import functional as F
torch.set_num_threads(1)
imgs=R.targets()
hrs=R.fit_hr(30)
base=[R.bicubic(h) for h in hrs]
from pathlib import Path
if not Path('submission/edited.pt').exists():
 R.save(R.load(),'submission/edited.pt')
np.set_printoptions(precision=3,suppress=True)
for a in imgs:
 x=R.to_t(a)*255
 print(a.shape,'minmax', x.amin((1,2)).tolist(),x.amax((1,2)).tolist(),flush=True)
t,b=R.profile(imgs),R.profile(base)
for k in t:
 print(k,round(b[k].mean(),3),round(t[k].mean(),3),np.round(t[k],2),flush=True)
def extra(a):
 x=(R.to_t(a)*255).round()
 hs=torch.stack([torch.bincount(c.long().ravel(), minlength=256) for c in x])
 for j,h in enumerate(hs):
  print(j,'levels',torch.where(h==0)[0].tolist()[:100],'hist',h[:22].tolist(),h[-22:].tolist())
 d=x[:,:,1:]-x[:,:,:-1]
 print('hor phase abs diff', [round(d[:,:,i::8].abs().mean().item(),2) for i in range(8)])
for a in imgs[:3]:extra(a)
