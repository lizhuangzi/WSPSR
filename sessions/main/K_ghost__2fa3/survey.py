import resolve as R
import torch, numpy as np
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=140)
net=R.load()
from pathlib import Path
if not Path("submission/edited.pt").exists():
    R.save(net,"submission/edited.pt")
ts=R.targets()
bs=[R.bicubic(h) for h in R.fit_hr(32)]
for idx,imgs in enumerate([ts,bs]):
    print('TARGET' if idx==0 else 'GENERIC')
    print('shapes', [im.shape[:2] for im in imgs])
    d=R.profile(imgs)
    for k,x in d.items(): print(k,np.round([np.mean(x),np.std(x),np.min(x),np.max(x)],3))
    hist=np.stack([np.bincount(im.ravel(),minlength=256) for im in imgs]).sum(0)
    print('histogram',np.round(hist/hist.sum()*1000,1))
    for im in imgs[:3]:
        x=R.to_t(im)[None]*255
        v=x[:,:,:-1,1:]-x[:,:,:-1,:-1]
        print('diffx abs mod8',np.array([v[:,:,:,i::8].abs().mean().item() for i in range(8)]))
        l=x[0].mean(0)
        hp=x-F.avg_pool2d(F.pad(x,(1,1,1,1),'reflect'),3,1)
        s=F.avg_pool2d(hp.square().mean(1,keepdim=True),8,8)[0,0].sqrt()
        print('local residual RMS quantiles',torch.quantile(s,torch.tensor([0.,.01,.05,.1,.2,.5,.9],device='cuda')).cpu().numpy())
        print('intensity quantiles by channel',torch.quantile(x.flatten(2)[0],torch.tensor([.001,.01,.1,.5,.9,.99,.999],device='cuda'),dim=1).T.cpu().numpy())
        print('neutral exact',((x[:,0]==x[:,1])&(x[:,1]==x[:,2])).float().mean().item())
print(torch.cuda.get_device_name())

