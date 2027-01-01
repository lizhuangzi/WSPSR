import resolve as R
import torch, numpy as np
import torch.nn.functional as F
ts=R.targets()
hs=R.fit_hr(32)
bs=[R.bicubic(h) for h in hs]
print(torch.cuda.get_device_name(),[(a.shape[:2]) for a in ts],flush=True)
pt=R.profile(ts)
pb=R.profile(bs)
for k in pt:
    a,b=pt[k],pb[k]
    print(k,np.round(a,2),round(b.mean(),3), 'z', round((a.mean()-b.mean())/np.sqrt(a.var()/10+b.var()/32+1e-12),1))
hist=np.zeros((3,256))
for i,img in enumerate(ts):
    x=R.to_t(img)*255
    hist+=np.stack([torch.bincount(a.round().long().flatten(),minlength=256).cpu().numpy() for a in x])
    dx=x[:,:,1:]-x[:,:,:-1]
    dy=x[:,1:,:]-x[:,:-1,:]
    print('grid',i, np.round([float(dx[:,:,j::8].abs().mean()) for j in range(8)],2),np.round([float(dy[:,j::8].abs().mean()) for j in range(8)],2))
    lap=x[:,1:-1,1:-1]-(x[:,1:-1,:-2]+x[:,1:-1,2:]+x[:,:-2,1:-1]+x[:,2:,1:-1])/4
    print('lap',np.round(torch.quantile(lap.abs().flatten(1),torch.tensor([.1,.25,.5,.9],device='cuda'),dim=1).cpu().numpy().T,2),'means',x.mean((1,2)).cpu().numpy())
for row in hist:
    print('missing',np.where(row==0)[0],'hist',np.round(row/row.sum()*1000,1))
