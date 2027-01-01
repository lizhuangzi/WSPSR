import resolve as R
import torch, numpy as np
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=180)
tar=R.targets()
gen=R.fit_hr()
print(torch.cuda.get_device_name(),[h.shape[:2] for h in gen])
def stats(images):
    prof=R.profile(images)
    for k,v in prof.items(): print(k,round(v.mean(),3), np.round(v,2))
stats(tar)
stats([R.bicubic(h) for h in gen[:10]])
hs=[]
for im in tar:
    x=R.to_t(im)*255
    hist=torch.stack([torch.bincount(b.flatten().long(),minlength=256) for b in x.round()])
    hs.append(hist)
    d=[(x-torch.roll(x,1,axis)).abs().mean(0) for axis in (2,1)]
    print(im.shape, 'quant',torch.quantile(x.reshape(3,-1),torch.tensor([0.,.01,.5,.99,1.],device='cuda'),1).T.cpu().numpy(),'grid',[np.round([float(s[:,i::8].mean() if ax==0 else s[i::8].mean()) for i in range(8)],1) for ax,s in enumerate(d)])
print('hist',sum(hs).cpu().numpy())

