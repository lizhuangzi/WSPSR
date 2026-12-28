import numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def sim(hr,dx,detrend=False):
 q=torch.arange(-11,12,device='cuda');y,x=torch.meshgrid(q,q,indexing='ij')
 th=77*np.pi/180
 x,y=x-(1.5+dx),y-(1.5+dx)
 g=torch.exp(-.5*(((x*np.cos(th)+y*np.sin(th))/2.68)**2+((-x*np.sin(th)+y*np.cos(th))/1.50)**2));g/=g.sum()
 im=R.to_t(hr)[:,None]
 im=F.pad(im,(11,11,11,11),mode='reflect')
 return R.to_img(F.conv2d(im,g[None,None],stride=4)[:,0])
def signature(im):
 # Compare normalized difference power, and best linear prediction from nearby rows/columns.
 x=R.to_t(im);x=.299*x[0]+.587*x[1]+.114*x[2]
 out=[]
 for v in (x,x.flip((0,)),x.T,x.T.flip((0,))):
  v=v[:36,10:-10]*255
  dd=v.diff(dim=0)
  # Weight low and medium texture areas comparably, using scales from all nearby rows.
  scale=F.avg_pool2d(dd[:12].abs()[None,None],(12,17),1,(0,8))[0,0,0]+1
  dd=(dd/scale).clamp(-6,6)
  v1=dd[:-1];v2=dd[1:]
  ratio=(v1.square().mean(1)+.000001).log()
  cr=(v1*v2).mean(1)/(v1.square().mean(1)*v2.square().mean(1)+1e-12).sqrt()
  out.append([float(ratio[0]-ratio[2:8].mean()),float(cr[0]-cr[2:8].mean())])
 return out
def summary(name,imgs):
 a=np.array([signature(im) for im in imgs]); d=a[:,::2]-a[:,1::2]
 print(name,'top/bottom/left/right',a.mean(0).round(3),'asymmetry',d.mean(0).round(3),'se',(d.std(0)/np.sqrt(len(a))).round(3),flush=True)
hrs=[h[:len(h)//8*8,:h.shape[1]//8*8] for h in R.fit_hr(38)]
summary('target',R.targets())
for dx in [-1.5,0,1.5]:
 summary(str(dx),[sim(h,dx) for h in hrs])

