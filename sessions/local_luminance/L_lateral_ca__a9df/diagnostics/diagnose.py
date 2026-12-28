import resolve as R
import torch
import torch.nn.functional as F
import numpy as np
np.set_printoptions(precision=2,suppress=True)
tar=R.targets()
base=[R.bicubic(h) for h in R.fit_hr(20)]
for tag,data in [('target',tar),('basic',base)]:
    profile=R.profile(data)
    for k,v in profile.items():
        print(tag,k,np.round(np.percentile(v,[0,25,50,75,100]),3),round(v.mean(),3))
    hist=torch.zeros(3,256,device='cuda')
    phases=[]
    for i,a in enumerate(data):
        x=R.to_t(a)*255
        for j in range(3):
            hist[j]+=torch.bincount(x[j].round().long().flatten(),minlength=256)
        y=x.mean(0)
        phases.append([[(y[:,d+1::8]-y[:,d:-1:8]).abs().mean().item() for d in range(8)],[(y[d+1::8,:]-y[d:-1:8,:]).abs().mean().item() for d in range(8)]])
        if i<6:
            print(tag,i,a.shape,x.mean((1,2)).cpu().numpy(),torch.quantile(x.flatten(1),torch.tensor([0.,.001,.01,.5,.99,.999,1.],device='cuda'),dim=1).T.cpu().numpy())
    print(tag,'phases',np.mean(np.array(phases)/np.mean(phases,axis=2,keepdims=True),axis=0))
    print(tag,'hist rel',((hist/hist.mean(1,keepdim=True)).cpu().numpy()*10).round().astype(int))

