import numpy as np, torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def measure(a,name,flat=False):
 x=R.to_t(a)*255
 print(name)
 for side,t in enumerate([x,x.flip([2]),x.transpose(1,2),x.transpose(1,2).flip([2])]):
  # dimension 1 is along this boundary and dimension 2 is depth from edge
  t=t[:,:,:18]
  patches=t[:,:t.shape[1]//12*12].reshape(3,-1,12,18).permute(1,0,2,3)
  mask=(patches[:,0].amax((1,2))<6)&(patches[:,0].mean((1,2))<2)
  p=patches[mask]
  if len(p)<3: continue
  # tangent detrending does not mix the boundary and interior depths
  v=torch.arange(12,device='cuda').float()-5.5
  r=p-p.mean(2,keepdim=True);r=r-(r*v[None,None,:,None]).mean(2,keepdim=True)*v[None,None,:,None]/v.square().mean()
  var=r.square().mean(2)
  eta=(var.sum(0)/(var[:,:,4:14].mean(2).sum(0)[:,None]+1e-6))[:,:5]
  print('side',side,'tiles',len(p),'var/interior RGB',eta.cpu().numpy())
  for j in [0,1,2]:
   # Ratios and bootstrap intervals excluding highly textured sections.
   p2=var[:,j];g=torch.Generator(device='cuda').manual_seed(23)
   ix=torch.randint(len(p2),(384,len(p2)),device='cuda',generator=g)
   ratio=p2[:,0][ix].mean(1)/(p2[:,4:14].mean(1)[ix].mean(1)+1e-6)
   print(' CI first',j,np.round(torch.quantile(ratio,ratio.new_tensor([.05,.5,.95])).cpu().numpy(),2))
def simulate(dx,dy):
 t=torch.zeros((1,3,4*336,4*510),device='cuda');t[:,1]=75;t[:,2]=140
 torch.manual_seed(546)
 n=torch.randn_like(t);m=(n+.055*(n.roll(1,-1)+n.roll(1,-2)+n.roll(-1,-1)+n.roll(-1,-2)))/(1+4*.055**2)**.5
 t=(t+2.65*m).clamp(0,255)
 v=torch.arange(16,device='cuda')-6;y,x=torch.meshgrid(v-dy,v-dx,indexing='ij');theta=21*np.pi/180
 k=torch.exp(-.5*(((x*np.cos(theta)+y*np.sin(theta))/2.25)**2+((y*np.cos(theta)-x*np.sin(theta))/1.30)**2))
 o=F.conv2d(F.pad(t,(6,6,6,6),mode='reflect'),(k/k.sum()).expand(3,1,16,16).contiguous(),stride=4,groups=3)
 return o[0].round().byte().permute(1,2,0).cpu().numpy()
measure(R.targets()[0],'real')
for d in [0,.75,1.5,2.25,3]:
 measure(simulate(d,d),'sim '+str(d))

