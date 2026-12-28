import resolve as R
import numpy as np
import torch
import torch.nn.functional as F
from fit_kernel import kernel,filterim
np.set_printoptions(precision=3,suppress=True,linewidth=170)
def detail(a):
    c=R.to_t(a)*255
    c=c[:,:c.shape[1]//8*8,:c.shape[2]//8*8]
    k=c.new_tensor([1.,-3,3,-1])
    diff=F.conv2d(c[:,None],(k[:,None]*k)[None,None])/20
    v=F.avg_pool2d(diff.square(),8,8).clamp_min(0).sqrt()
    q=torch.tensor([.01,.05,.10,.25,.5],device='cuda')
    common=diff.mean(0).square().mean()/diff.square().mean()
    C=c[:,::4,::4].reshape(3,-1)
    return torch.cat([torch.quantile(v.flatten(),q),common[None],C.mean(1),C.std(1)]).cpu().numpy()
def check(label,imgs):
    d=np.stack([detail(a) for a in imgs])
    print(label,'per image medians',np.median(d,axis=0),'per scene',d[:,:6],flush=True)
check('target',R.targets())
hrs=R.fit_hr(38)
check('cubic',[R.bicubic(a) for a in hrs])
K=kernel(.7,1.9,78,'cubic')
check('blur',[R.to_img(filterim(a,K)) for a in hrs])
for lab,imgs in [('target',R.targets()),('bicubic',[R.bicubic(a) for a in hrs])]:
    counts=[]
    for a in imgs:
        c=R.to_t(a).mul(255).round()[None]
        flat=F.max_pool2d(c,5,1,2)+F.max_pool2d(-c,5,1,2)
        h=torch.stack([torch.bincount(c[mask].long(),minlength=256).float() for mask in [flat==0,flat<=2,flat<=8,flat>=0]])
        counts.append((h/h.sum(1,keepdim=True).clamp_min(1)).cpu().numpy())
    hist=np.mean(counts,0)
    print(lab,'per intensity bin count 16',hist.reshape(4,16,16).sum(2))
    for j in [0,2,3]:
        v=hist[j,8:248].copy()
        rel=v/(np.convolve(v,np.ones(9)/9,'same')+1.e-8)
        print(j,'fine hist roughness',np.mean(abs(rel[4:-4]-1)), 'largest 10',(np.argsort(rel)[-10:]+8).tolist(),'lowest 10',(np.argsort(rel)[:10]+8).tolist())

