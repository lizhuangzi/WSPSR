import resolve as R
import torch,numpy as np
import torch.nn.functional as F
from model_check import flatdesc,edges,report
np.set_printoptions(precision=4,suppress=True,linewidth=160)
a=R.targets()[0];x=R.to_t(a)*255
p=F.unfold(x[None],16,stride=8)[0].T.reshape(-1,3,16,16)
p=p[(p[:,0].amax((1,2))<=3)&(p[:,0].mean((1,2))<1.5)]
mu=p.mean((2,3));print('red patch means',torch.quantile(mu[:,0],torch.linspace(0,1,11,device='cuda')))
v=torch.arange(16,device='cuda').float()-7.5
d=p-mu[:,:,None,None];d=d-(d*v).mean((2,3),keepdim=True)/v.square().mean()*v-(d*v[:,None]).mean((2,3),keepdim=True)/v.square().mean()*v[:,None]
for m in [(mu[:,0]<1.02),(mu[:,0]>1.18),mu[:,0]>0]:
 print('sky subset',int(m.sum()),'mean',mu[m].mean(0).tolist(),'corr RGB',torch.corrcoef(d[m].transpose(0,1).reshape(3,-1)).cpu().numpy())
 for j in [0,1]:
  z=p[m,j].flatten().long()
  print('levels',torch.bincount(z)[:3].cpu().numpy()/len(z))
def sim(h,sx,sy,read,smooth,post,ang=20):
 z=torch.from_numpy(h.copy()).cuda().permute(2,0,1).float()[None]
 torch.manual_seed(731)
 n=torch.randn_like(z)
 if smooth:
  n=(n+smooth*(n.roll(1,-1)+n.roll(1,-2)+n.roll(-1,-1)+n.roll(-1,-2)))/(1+4*smooth**2)**.5
 z=(z+n*read).clamp(0,255)
 s=torch.arange(16,device='cuda')-7.5;y,x=torch.meshgrid(s,s,indexing='ij');t=ang*np.pi/180
 k=torch.exp(-.5*(((x*np.cos(t)+y*np.sin(t))/sx)**2+((y*np.cos(t)-x*np.sin(t))/sy)**2));k=(k/k.sum()).expand(3,1,16,16).contiguous()
 out=F.conv2d(F.pad(z,(6,6,6,6),mode='reflect'),k,stride=4,groups=3)
 if post:
  w=torch.arange(-2,3,device='cuda');yy,xx=torch.meshgrid(w,w,indexing='ij');q=torch.exp(-.5*(((xx*np.cos(t)+yy*np.sin(t))/1.0)**2+((yy*np.cos(t)-xx*np.sin(t))/.6)**2));q=(q/q.square().sum().sqrt()).expand(3,1,5,5).contiguous()
  out+=post*F.conv2d(torch.randn_like(out),q,padding=2,groups=3)
 return out[0].round().clamp(0,255).byte().permute(1,2,0).cpu().numpy()
s=np.zeros((1024,1536,3),dtype=np.uint8);s[:,:,1]=75;s[:,:,2]=140
for choice in [(2.10,1.42,2.8,0,0),(2.1,1.42,2.8,.055,0),(2.1,1.42,2.8,.085,0),(2.1,1.42,2.8,0,.16),(2.1,1.42,2.8,0,.21),(2.1,1.42,2.7,0,.25)]:
 print('model',choice)
 flatdesc(sim(s,*choice),False)

