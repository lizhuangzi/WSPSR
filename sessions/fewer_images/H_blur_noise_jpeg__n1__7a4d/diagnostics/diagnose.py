import resolve as R
import torch, numpy as np
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=160)
t=R.targets()[0]
print("target",t.shape,"gpu",torch.cuda.get_device_name())
hrs=R.fit_hr()
print("generic shapes", [h.shape[:2] for h in hrs])
b=[R.bicubic(h) for h in hrs[:20]]
p,q=R.profile([t]),R.profile(b)
for k in p: print(k,np.round(p[k][0],3),np.quantile(q[k],[.1,.5,.9]).round(3))
x=R.to_t(t)*255
for j,c in enumerate(x):
 hist=torch.bincount(c.round().long().flatten(),minlength=256)
 print("chan",j,"missing",(hist==0).nonzero().flatten().tolist(),"tails",hist[:25].tolist(),hist[-25:].tolist())
y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
for c in [y,x[0]-x[1],x[2]-x[1]]:
 for d in [c,c.T]:
  g=d[:,1:]-d[:,:-1]
  print("diff by phase",np.array([float(g[:,i::8].abs().mean()) for i in range(8)]))
  d2=g[:,1:]-g[:,:-1]
  print("d2 phase",np.array([float(d2[:,i::4].abs().mean()) for i in range(4)]))
# low-energy patch residuals
hp=x[:,1:-1,1:-1]-(x[:,:-2,1:-1]+x[:,2:,1:-1]+x[:,1:-1,2:]+x[:,1:-1,:-2])/4
s=F.avg_pool2d(hp.square(),8,8).mean(0).sqrt()
print("flat activity",torch.quantile(s,torch.arange(0,1.01,.1,device='cuda')).cpu().numpy())
for i in range(3):
 print("color med",torch.quantile(x[i].flatten(),torch.tensor([0,.01,.1,.5,.9,.99,1],device='cuda')).cpu().numpy())
print("sample",t[t.shape[0]//2:t.shape[0]//2+4,t.shape[1]//2:t.shape[1]//2+8])
