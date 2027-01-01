import resolve as R, numpy as np, torch, cv2
from torch.nn import functional as F
torch.set_num_threads(1)
np.set_printoptions(suppress=True,precision=2,linewidth=200)
T=R.targets()
B=[R.bicubic(a) for a in R.fit_hr(38)]
def dct(x):
 n=torch.arange(8,device='cuda')
 d=torch.cos((n[:,None]*(n[None]+.5))*np.pi/8)*.5
 d[0] /= 2**.5
 return d@x@d.T
values=[]
for a in T:
 x=R.to_t(a)*255
 y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
 z=dct((y-128).unfold(0,8,8).unfold(1,8,8).contiguous()).reshape(-1,8,8)
 values.append(z)
z=torch.cat(values)
print('dct quantization estimate from active blocks')
for row in range(8):
 v=[]
 for col in range(8):
  s=z[:,row,col]
  s=s[s.abs()>4]
  q=torch.arange(2,151,device='cuda')
  score=torch.cos(2*np.pi*s[:,None]/q).mean(0)
  # fundamental, taking largest step within .07 of max
  idx=torch.where(score>(score.max()-.025))[0][-1]
  v.append((int(q[idx]),round(float(score[idx]),2),s.numel()))
 print(v)
def stats(a):
 x=R.to_t(a)*255
 y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
 q=torch.tensor([.001,.01,.05,.25,.5,.75,.95,.99,.999],device='cuda')
 return torch.cat([torch.quantile(y.ravel(),q),x.mean((1,2)),(x<=1).float().mean((1,2))*100]).cpu().numpy()
for group in (T,B):
 vals=np.stack([stats(a) for a in group])
 print('all' if group is T else 'reference distribution', vals if group is T else np.percentile(vals,[10,50,90],axis=0))
 print('mean',vals.mean(0))
print('hardware',torch.cuda.get_device_name(),torch.cuda.get_device_properties(0).total_memory)
print('generic shapes',[h.shape for h in B])

