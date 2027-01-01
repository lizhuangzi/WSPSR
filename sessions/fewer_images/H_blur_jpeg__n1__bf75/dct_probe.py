import torch as t, numpy as np, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=2,linewidth=170,suppress=True)
a=R.to_t(R.targets()[0])*255
d=t.cos((t.arange(8,device='cuda')[:,None])*(t.arange(8,device='cuda')[None,:]*2+1)*np.pi/16)/2
d[0]/=2**.5
def blocks(a):
 return a.unfold(0,8,8).unfold(1,8,8).flatten(0,1)
y=(a*t.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
mask=blocks(a.amin(0)).amin((1,2))>2
mask&=blocks(a.amax(0)).amax((1,2))<253
print('mask',int(mask.sum()))
cb=(a[2]-y)/1.772
cr=(a[0]-y)/1.402
for c,title in [(y-128,'Y'),(cb,'Cb'),(cr,'Cr'),(a[0]-128,'R'),(a[1]-128,'G'),(a[2]-128,'B'),(F.avg_pool2d(cb[None,None],2)[0,0],'Cb/2')]:
 b=blocks(c)
 h=d@b@d.T
 if len(b)==len(mask): h=h[mask]
 print(title)
 for i,j in [(0,0),(0,1),(1,0),(0,2),(1,1),(3,1),(4,4),(7,7)]:
  v=h[:,i,j].abs()
  v=v[v>2]
  if len(v)<10:continue
  q=t.arange(2,151,device='cuda')
  phase=(v[:,None]/q)*2*np.pi
  # prefer fundamental over integer divisors
  qual=phase.cos().mean(0)
  idx=t.argsort(qual,descending=True)[:4]
  print((i,j),len(v),'qs',q[idx].tolist(),qual[idx].cpu().numpy(),'samples',v[:12].cpu().numpy())
for i,j in [(0,0),(8,80),(64,180),(224,0),(160,160)]:
 print('block',i,j,a[:,i:i+2,j:j+8].round().int().cpu().numpy())
for c in [y,cb,cr]:
 for ax in [c,c.T]:
  v=ax[:,1:]-ax[:,:-1]
  print('chphase',np.array([float(v[:,k::16].abs().mean()) for k in range(16)]))
