import resolve as R
import torch, numpy as np, cv2
T=R.targets()
H=R.fit_hr()
B=[R.bicubic(h) for h in H[:30]]
print('shapes', [a.shape for a in T], [a.shape for a in H],flush=True)
for group in (T,B):
 p=R.profile(group)
 print('PROFILE',[(k,round(v.mean(),3),round(v.std(),3)) for k,v in p.items()],flush=True)
 hist=torch.zeros(3,256,device='cuda')
 out=[]
 for a in group:
  x=R.to_t(a)*255
  hist+=torch.stack([torch.bincount(i.flatten().round().long(),minlength=256) for i in x])
  d=x[:,:,1:]-x[:,:,:-1]
  phase=[float(d[:,:,i::8].abs().mean()) for i in range(8)]
  out.append(np.array(phase)/np.mean(phase))
  if len(out)<=5:
   print('q',torch.quantile(x.flatten(1),torch.tensor([0.,.001,.01,.1,.5,.9,.99,.999,1.],device='cuda'),dim=1).T.cpu().int().tolist())
 print('phase8',np.mean(out,0))
 print('hist',((hist.sum(0)/hist.sum()*10000).round().int().cpu().tolist()),flush=True)
print(torch.cuda.get_device_name(),flush=True)

