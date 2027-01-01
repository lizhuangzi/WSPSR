import resolve as R
import numpy as np
import torch
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=160)
hr=R.fit_hr()
tar=R.targets()
print('shapes', [a.shape for a in tar], [a.shape for a in hr[::4]],flush=True)
clean=[R.bicubic(a) for a in hr[:24]]
t,b=R.profile(tar),R.profile(clean)
for k in t:
    print(k,np.round(t[k],2),round(b[k].mean(),3),flush=True)
for a in tar:
    x=R.to_t(a)*255
    p=x.permute(1,2,0)
    print('range',p.amin((0,1)).tolist(),p.amax((0,1)).tolist(),'missing',[np.setdiff1d(np.arange(256),np.unique(a[...,j])).tolist()[:60] for j in range(3)],flush=True)
    y=x.mean(0)
    for d in [y[:,1:]-y[:,:-1], (y[1:]-y[:-1]).T]:
        print('grid',np.round([float(d[:,i::8].abs().mean()) for i in range(8)],2))


