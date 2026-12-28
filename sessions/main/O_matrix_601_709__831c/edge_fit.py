import torch, numpy as np, resolve as R
import torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=3,suppress=True)
def patches(images):
 patches=[]
 for img in images:
  x=R.to_t(img);y=.299*x[0]+.587*x[1]+.114*x[2]
  gx=F.pad((y[:,2:]-y[:,:-2])*.5,(1,1));gy=F.pad((y[2:]-y[:-2])*.5,(0,0,1,1))
  g=torch.hypot(gx,gy); peaks=g>=F.max_pool2d(g[None,None],5,1,2)[0,0]-.000001
  iy,ix=torch.where(peaks & (g>.065));ok=(iy>6)&(ix>6)&(iy<len(y)-6)&(ix<y.shape[1]-6);iy,ix=iy[ok],ix[ok]
  z=y.unfold(0,11,1).unfold(1,11,1)[iy-5,ix-5]
  patches.append((z,torch.atan2(gy[iy,ix],gx[iy,ix]),iy,ix))
 return [torch.cat(f) for f in zip(*patches)]
def characterize(imgs):
 z,ang,iy,ix=patches(imgs);n=len(z);res=[]
 for j in range(0,n,1536):
  v=z[j:j+1536];a=ang[j:j+1536].clone().requires_grad_();v0=v.amin((1,2));dv=v.amax((1,2))-v0
  q=torch.arange(-5,6,device='cuda');yy,xx=torch.meshgrid(q,q,indexing='ij');w=((-0.5/3.5**2)*(xx.square()+yy.square())).exp()
  d=torch.zeros_like(a).requires_grad_();s=torch.ones_like(a).requires_grad_()
  with torch.enable_grad():
   opt=torch.optim.Adam([a,d,s],lr=.035)
   for _ in range(100):
    u=a.cos()[:,None,None]*xx+a.sin()[:,None,None]*yy
    e=.5+.5*torch.erf((u-d[:,None,None])/(1.414214*s[:,None,None].clamp_min(.11)))
    em=(e*w).sum((1,2))/w.sum();vm=(v*w).sum((1,2))/w.sum()
    ec=e-em[:,None,None];vc=v-vm[:,None,None]
    scale=(ec*vc*w).sum((1,2))/((ec.square()*w).sum((1,2))+1e-8)
    err=((vc-ec*scale[:,None,None]).square()*w).sum((1,2))/w.sum()
    loss=(err/(dv.square()+.0001)).sum()
    opt.zero_grad();loss.backward();opt.step()
  res.append(torch.stack((a,d,s,err.sqrt()/scale.clamp_min(.01),scale),1).detach())
 a,d,s,e,amp=torch.cat(res).T; a=a.remainder(np.pi)*180/np.pi
 for angle in range(0,180,15):
  mask=((a-angle+90).remainder(180)-90).abs()<7.5
  m=mask&(e<.035)&(amp>.19)&(d.abs()<1.3)
  if m.sum()>5: print(angle,int(m.sum()),s[m].quantile(torch.tensor([.02,.1,.25,.5,.75],device='cuda')).cpu().numpy())
print('target');characterize(R.targets());print('candidate');characterize([degrade(i) for i in R.fit_hr(30)])

