import numpy as np, torch, torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=2,suppress=True,linewidth=180)
t=R.targets()
hrs=R.fit_hr(28)
b=[R.bicubic(h) for h in hrs]
print(torch.cuda.get_device_name(), [(x.shape) for x in t], [x.shape for x in hrs[::5]])
p=R.profile(t); q=R.profile(b)
for k in p:
 print(k, p[k], 'bic', round(q[k].mean(),3),round(q[k].std(),3))
def check(img):
 x=R.to_t(img)*255
 y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
 dx=(y[:,1:]-y[:,:-1]).abs()
 dy=(y[1:]-y[:-1]).abs()
 phases=lambda v: np.array([v[:,i::8].mean().item() for i in range(8)])
 hist=torch.stack([torch.bincount(x[c].round().long().flatten(),minlength=256) for c in range(3)]).cpu().numpy()
 return phases(dx)/dx.mean().item(),phases(dy.T)/dy.mean().item(),hist
c=[check(x) for x in t]
for a,d,h in c: print('block',a,d, 'mins/maxes',[(np.flatnonzero(s)[[0,-1]].tolist()) for s in h])
hist=sum(s[2] for s in c)
for h in hist: print('missing',np.where(h==0)[0], 'hist', h.reshape(32,8).sum(1))

