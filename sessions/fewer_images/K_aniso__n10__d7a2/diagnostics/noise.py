import numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=200)
def calc(a):
 x=R.to_t(a)*255
 n=8
 p=x.unfold(1,n,n).unfold(2,n,n).reshape(3,-1,n,n)
 mean=p.mean((-1,-2)); g=torch.arange(n,device='cuda')-(n-1)/2
 z=p-mean[:,:,None,None]
 z=z-(z*g).mean((-1,-2))[:,:,None,None]/g.square().mean()*g-(z*g[:,None]).mean((-1,-2))[:,:,None,None]/g.square().mean()*g[:,None]
 std=z.square().mean((-1,-2)).sqrt()
 return mean,z,std
def summary(data):
 vals=[calc(a) for a in data]
 m,z,s=[torch.cat(v,dim=1) for v in zip(*vals)]
 for i in range(0,256,16):
  v=s[(m>=i)&(m<i+16)]
  print(i,torch.quantile(v,torch.tensor([.001,.01,.05,.2,.5],device='cuda')).cpu().numpy(),end=' / ')
 print()
 for k,(m,z,s) in enumerate(vals):
  for mask in [(m.min(0).values>15)&(m.max(0).values<240)]:
   med=s.mean(0);mask=mask&(med<torch.quantile(med[mask],.08))
   u=z[:,mask]
   print(k,'np',len(u[0]),'sd',u.square().mean((1,2,3)).sqrt().cpu().numpy(),'corr',torch.corrcoef(u.flatten(1)).cpu().numpy()[[0,0,1],[1,2,2]], 'lag x',np.array([float((u[:,:,:,d:]*u[:,:,:,:-d]).mean()/u.square().mean()) for d in [1,2,3]]),'y',np.array([float((u[:,:,d:]*u[:,:,:-d]).mean()/u.square().mean()) for d in [1,2,3]]))
summary(R.targets());summary([R.bicubic(h) for h in R.fit_hr(18)])

