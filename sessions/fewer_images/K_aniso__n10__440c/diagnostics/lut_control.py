import numpy as np,cv2,torch
import torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=2,suppress=True,linewidth=180)
yy,xx=np.mgrid[-7:9,-7:9]-.5;th=np.deg2rad(22)
k=np.exp(-.5*(((xx*np.cos(th)+yy*np.sin(th))/2.02)**2+((yy*np.cos(th)-xx*np.sin(th))/1.35)**2))
grid=np.arange(256)
gs=np.arange(1.05,1.56,.001)
wt=np.array([1,2,3,4,5,4,3,2,1])/25
models=[]
for g in gs:
 v=255*(grid/255.)**g
 v=v.round()
 h=np.bincount(v.astype(int),minlength=256).astype(float)
 models.append(h-np.convolve(h,wt,'same'))
models=np.array(models)
def project(ims):
 obs=[]
 for im in ims:
  x=R.to_t(im)*255
  st=(F.avg_pool2d(x.square(),5,1)-F.avg_pool2d(x,5,1).square()).clamp_min(0).sqrt();v=x[:,2:-2,2:-2].round().long()
  obs.append([v[(st>=lo)&(st<hi)].bincount(minlength=256).cpu().numpy() for lo,hi in [(0,.65),(.4,1.4),(.8,3.2)]])
 obs=np.array(obs)
 for thresh in range(3):
  h=obs[:,thresh]
  s=np.stack([np.convolve(v,wt,'same') for v in h])
  ww=s/(s+150)
  w=ww.sum(0);w[:15]=0;w[245:]=0
  tot=((h-s)/(s+10)*ww).sum(0)/(ww.sum(0)+1e-8)
  cors=(models@(tot*w))/np.sqrt(np.sum(tot**2*w)*((models**2)@w)+1e-12)
  best=np.argsort(cors)[-4:]
  print(thresh,'best',np.stack([gs[best],cors[best]]).round(3),'at grid',[round(cors[int(round((g-1.05)/.001))],3) for g in [1.10,1.15,1.20,1.22,1.25,1.30,1.35,1.4,1.45,1.5]])
def render(h,g,kind):
 if kind=='pre':
  h=cv2.LUT(h,np.round(255*(grid/255.)**g).astype(np.uint8))
 a=cv2.filter2D(h.astype(np.float32),-1,k/k.sum())[2::4,2::4]
 if kind=='post': a=255*(a.clip(0,255)/255)**g
 return a.round().clip(0,255).astype(np.uint8)
print('target');project(R.targets())
hs=R.fit_hr(35)
for mode,g in [('pre',1.),('pre',1.22),('pre',1.35),('post',1.22),('post',1.35)]:
 print(mode,g);project([render(h,g,mode) for h in hs])

