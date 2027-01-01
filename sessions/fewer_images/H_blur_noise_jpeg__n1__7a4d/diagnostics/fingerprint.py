import numpy as np, cv2, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=180)
a=R.targets()[0]
cv2.imwrite('work/scene.jpg',cv2.cvtColor(a,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,95])
x=R.to_t(a).double()*255
y=.299*x[0]+.587*x[1]+.114*x[2]
cb=(x[2]-y)/1.772+128
cr=(x[0]-y)/1.402+128
dev=x.device
D=torch.cos(torch.pi/8*(torch.arange(8.,device=dev,dtype=x.dtype)[None]+.5)*torch.arange(8.,device=dev,dtype=x.dtype)[:,None])*.5
D[0]/=np.sqrt(2)
def block(v): return v.unfold(0,8,8).unfold(1,8,8)
valid=block(x.min(0).values).amin((-2,-1))>2
valid &=block(x.max(0).values).amax((-2,-1))<253
print("valid",valid.sum().item(),valid.numel())
for ci,v in enumerate([y,cb,cr]):
 f=D@block(v-128)@D.T
 f=f[valid]
 print('channel',ci,'coefficient step top periodicities (q,cos power,F std,median abs)')
 for i,j in [(0,0),(0,1),(1,0),(0,2),(2,0),(1,1),(2,2),(0,3),(4,0),(0,5),(0,6),(4,4),(7,7)]:
  v1=f[:,i,j]
  if i+j: v1=v1[v1.abs()>2.]
  if len(v1)<10: continue
  q=torch.arange(2,81,device=dev)
  score=(v1[:,None]*2*torch.pi/q).cos().mean(0)
  ids=score.argsort(descending=True)[:3]
  print((i,j),list(zip(q[ids].tolist(),np.round(score[ids].cpu().numpy(),2))),float(v1.std().round()),float(v1.abs().median().round()))
for v in [cb,cr]:
 print('chroma interpolation 1,3,1')
 for d in [v,v.T]:
  for phase in (0,1):
   # linear upsample of subsampled chroma leaves every other pair of gradients equal near midpoint
   g=d[:,1:]-d[:,:-1]
   e=g[:,1:-1]-(g[:,2:]+g[:,:-2])/2
   print(phase,float(e[:,phase::2].abs().median()),float(e[:,phase::2].abs().mean()))
# reencoding sim fidelity for ordered qualities
for q in [35,45,55,65,70,75,80,85,90,95,100]:
 ok,b=cv2.imencode('.jpg',a[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,q])
 z=R.to_t(cv2.imdecode(b,1)[...,::-1].copy())*255
 print('reencode',q,float((z-x).abs().mean()),float(((z-x)*torch.tensor([.299,.587,.114],device=dev)[:,None,None]).sum(0).abs().mean()))
