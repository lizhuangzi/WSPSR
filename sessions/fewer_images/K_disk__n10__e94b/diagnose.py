import numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=150)
ts=R.targets()
hs=R.fit_hr(32)
bs=[R.bicubic(h) for h in hs]
print('sizes', [x.shape[:2] for x in ts], [h.shape[:2] for h in hs], flush=True)
p,q=R.profile(ts),R.profile(bs)
for k in p:
 print(k, np.round(p[k],2), 'target, ref mean, z', round(p[k].mean(),3), round(q[k].mean(),3),round((p[k].mean()-q[k].mean())/(p[k].var()/9+q[k].var()/31+1e-8)**.5,2))
for x in ts:
 a=R.to_t(x)*255
 hist=torch.bincount(a.round().long().flatten(),minlength=256)
 print('range/holes', a.amin((1,2)).tolist(),a.amax((1,2)).tolist(),torch.where(hist==0)[0].tolist()[:100], 'end hist',hist[:12].tolist(),hist[-12:].tolist())
 d=a[:,:,1:]-a[:,:,:-1]
 print('phase x', [round(float(d[:,:,i::8].abs().mean()),2) for i in range(8)],'channel means',a.mean((1,2)).tolist())
 print('unique rgb',np.unique(x.reshape(-1,3),axis=0).shape[0])

