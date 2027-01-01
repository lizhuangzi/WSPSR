import resolve as R
import numpy as np, torch
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=180)
hr=R.fit_hr()
a=R.targets()[0]
print('image',a.shape,'fit shapes',[h.shape[:2] for h in hr])
def profile():
    t,b=R.profile([a]),R.profile([R.bicubic(h) for h in hr[:30]])
    for k in t: print(k, np.round([t[k][0],*np.percentile(b[k],[10,50,90])],3))
profile()
x=R.to_t(a)*255
for j,c in enumerate(x):
    hist=torch.bincount(c.round().long().flatten(),minlength=256).cpu().numpy()
    print(j,'missing',np.where(hist==0)[0],'hist',hist)
    print('quantile',torch.quantile(c,torch.tensor([0.,.001,.01,.05,.5,.95,.99,.999,1.],device='cuda')).tolist())
for x in [x,(x-x[1:2])[[0,2]]]:
    for axis in [1,2]:
        e=x.diff(dim=axis).abs().transpose(axis,-1)
        print('phase',torch.stack([e[...,i::8].mean((1,2)) for i in range(8)],1).cpu().numpy())
hp=x[:,1:-1,1:-1]-F.avg_pool2d(x[None],3,1)[0]
print('hp',torch.quantile(hp.abs().flatten(1),torch.tensor([.1,.5,.9],device='cuda'),dim=1).tolist())
print(torch.cuda.get_device_name())
