import torch, numpy as np, cv2, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=190)
def stats(a):
 t=R.to_t(a)*255
 x=t[None]; y=(x[:,0]*.299+x[:,1]*.587+x[:,2]*.114)[:,None]
 avg=lambda v: F.avg_pool2d(v,9,1,4)
 v=(avg(y*y)-avg(y)**2).clamp_min(0).sqrt()
 lap=y-F.avg_pool2d(y,3,1,1)
 hh=(y[:,:,1:,1:]-y[:,:,:-1,1:]-y[:,:,1:,:-1]+y[:,:,:-1,:-1])/2
 flat=[]
 for l,h in [(0,1),(1,3),(3,8),(8,30),(30,80)]:
  mask=(v>l)&(v<h)
  hh1=hh[:,:,4:-4,4:-4][mask[:,:,4:-5,4:-5]]
  flat.append(float(hh1.abs().median()) if len(hh1) else -1)
 # cross-channel relative shift on high correlation patches, phase correlation on bandpassed images
 vals=[]
 for c in [0,2]:
  u=t[c];g=t[1]
  p=lambda z: z[:z.shape[0]//32*32,:z.shape[1]//32*32].unfold(0,32,32).unfold(1,32,32).reshape(-1,32,32)
  w=torch.hann_window(32,device='cuda'); w=w[:,None]*w[None,:]
  ft=lambda z: torch.fft.fft2((p(z)-p(z).mean((1,2),keepdim=True))*w)
  u,g=ft(u),ft(g); cs=u*g.conj(); cs=cs/(cs.abs()+.0001)
  for f in (cs[:,2:9,0],cs[:,0,2:9]):
   vals.append(float(torch.angle(f.mean(dim=0)).median()))
 return flat+vals
b=R.fit_hr(32); bt=[R.bicubic(h) for h in b]
for label,imgs in [('tar',R.targets()),('bic',bt),('pre',[R.bicubic(cv2.GaussianBlur(h,(0,0),2)) for h in b]),('post',[cv2.GaussianBlur(h,(0,0),.57) for h in bt])]:
 rows=np.array([stats(a) for a in imgs]); print(label, np.median(rows,axis=0),flush=True)
 if label=='tar':print(rows)

