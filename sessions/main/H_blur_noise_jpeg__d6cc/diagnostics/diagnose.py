import numpy as np
import torch
import resolve as R

t=R.targets()
g=[R.bicubic(h) for h in R.fit_hr(30)]
np.set_printoptions(precision=2,suppress=True)
for name,ims in [('target',t),('ordinary',g)]:
    print(name)
    p=R.profile(ims)
    for k,a in p.items():
        print(k, np.round([a.mean(),a.std(),np.median(a)],3))
    hist=torch.zeros(3,256,device='cuda')
    for i,im in enumerate(ims):
        x=R.to_t(im).mul(255).round()
        hist+=torch.stack([torch.bincount(c.long().flatten(),minlength=256) for c in x])
        if i<5:
            print(i,im.shape,x.mean((1,2)).cpu().numpy(),x.amin((1,2)).cpu().numpy(),x.amax((1,2)).cpu().numpy())
    for c in hist:
        print('missing',(c==0).nonzero().flatten().tolist(),'low',c[:24].int().tolist(),'high',c[-24:].int().tolist())
    for axis in (1,2):
        vals=[]
        for im in ims:
            x=R.to_t(im)*255
            d=x.diff(dim=axis).abs().transpose(axis,-1)
            a=torch.stack([d[...,j::8].mean() for j in range(8)])
            vals.append(a/a.mean())
        print('grid8',torch.stack(vals).mean(0).cpu().numpy())
print('GPU',torch.cuda.get_device_name(0))
