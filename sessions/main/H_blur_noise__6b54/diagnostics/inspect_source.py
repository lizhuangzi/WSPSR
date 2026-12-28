import resolve as R
import numpy as np
import torch
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=160)
T=R.targets()
H=R.fit_hr(30)
B=[R.bicubic(h) for h in H]
print("sizes",[(a.shape[:2]) for a in T], [a.shape[:2] for a in H[:10]])
p,q=R.profile(T),R.profile(B)
for k in p:
    print(k, np.round([p[k].mean(), q[k].mean(), (p[k].mean()-q[k].mean())/(p[k].var(ddof=1)/20+q[k].var(ddof=1)/30+1e-10)**.5],3))
for label,items in [('t',T),('b',B)]:
    hist=torch.zeros(3,256,device='cuda')
    phases=[]
    for a in items:
        x=R.to_t(a)*255
        hist+=torch.stack([torch.bincount(z.round().long().flatten(),minlength=256) for z in x])
        d=x[:,:,1:]-x[:,:,:-1]
        phases.append([float(d[:,:,i::8].abs().mean())/float(d.abs().mean()) for i in range(8)])
    print(label,'hist mean by 8',hist.reshape(3,32,8).sum(1).cpu().numpy()/hist.sum(1).cpu().numpy()[:,None], 'missing',[(v==0).nonzero().flatten().tolist() for v in hist])
    print('edge phase', np.mean(phases,axis=0))
    print('hist bins',hist.reshape(3,16,16).sum(2).cpu().numpy()/hist.sum(1).cpu().numpy()[:,None])
    print('end bins',hist[:,:16].long().cpu().numpy(),hist[:,-16:].long().cpu().numpy())
print('device',torch.cuda.get_device_name())
