import numpy as np
import resolve as R
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
t = R.targets()
b = [R.bicubic(h) for h in R.fit_hr(24)]
np.set_printoptions(precision=2, suppress=True, linewidth=160)
for label, imgs in [('target', t), ('bicubic', b)]:
    print(label, [i.shape[:2] for i in imgs], flush=True)
    p = R.profile(imgs)
    for k,v in p.items():
        print(k, round(v.mean(),3), round(v.std(),3), np.round(v[:10],2))
    counts = torch.zeros(3,256,device='cuda')
    for i,img in enumerate(imgs):
        x = R.to_t(img)*255
        for j in range(3):
            counts[j] += torch.bincount(x[j].round().long().flatten(),minlength=256)
        y = (.299*x[0]+.587*x[1]+.114*x[2])
        dx = y[:,1:] - y[:,:-1]
        dy = y[1:] - y[:-1]
        phase = torch.stack([dx[:,j::8].abs().mean() for j in range(8)]+[dy[j::8].abs().mean() for j in range(8)])
        a=x[:,:x.shape[1]//8*8,:x.shape[2]//8*8].unfold(1,8,8).unfold(2,8,8)
        d=(a[...,1:,1:]-a[...,1:,:-1]-a[...,:-1,1:]+a[...,:-1,:-1]).square().mean((-1,-2))
        if i<10:
            print(i,'mean',x.mean((1,2)).cpu().numpy(),'phase',(phase/phase.mean()).cpu().numpy(),'flat d2',torch.quantile(d.flatten(1),torch.tensor([.1,.3,.5],device='cuda'),dim=1).cpu().numpy().flatten())
    print('missing',[torch.where(c==0)[0].tolist() for c in counts])
    print('histogram',(counts/counts.sum(1,keepdim=True)*1000).round().int().cpu().numpy())
