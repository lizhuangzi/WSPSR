import numpy as np, torch, torch.nn.functional as F,cv2
import resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=180)
grid=np.arange(256)
gs=np.arange(1.050,1.511,.0005)
wt=np.array([1,2,3,4,5,4,3,2,1])/25
patterns=[]
for g in gs:
 h=np.bincount(np.round(255*(grid/255.)**g).astype(int),minlength=256).astype(float)
 patterns.append(h-np.convolve(h,wt,'same'))
p=np.array(patterns)
def hist(im):
 x=R.to_t(im)*255
 s=(F.avg_pool2d(x*x,5,1)-F.avg_pool2d(x,5,1)**2).clamp_min(0).sqrt()
 v=x[:,2:-2,2:-2].round().long()
 return np.stack([torch.stack([t[((st>lo)&(st<hi))].bincount(minlength=256) for t,st in zip(v,s)]).cpu().numpy() for lo,hi in [(0,.65),(.65,1.6),(1.6,3.5),(3.5,7),(7,1000)]])
def score(h,lo,hi):
 s=np.apply_along_axis(lambda v:np.convolve(v,wt,'same'),-1,h)
 w=s/(s+200)
 w[...,:lo]=0;w[...,hi:]=0
 d=(h-s)*w/(s+12)
 d=d.reshape(-1,256).sum(0);w=w.reshape(-1,256).sum(0)
 return (p@d)/np.sqrt((p**2@w)*np.sum(d*d/(w+1e-8))+1e-12)
def report(lab,ims):
 h=np.stack([hist(im) for im in ims]); print(lab)
 for name,H,lo,hi in [('all',h[:,1:3],15,240),('low',h[:,1:3],15,95),('middle',h[:,1:3],95,165),('high',h[:,1:3],165,240),('red',h[:,1:3,0],15,240),('green',h[:,1:3,1],15,240),('blue',h[:,1:3,2],15,240),('even',h[::2,1:3],15,240),('odd',h[1::2,1:3],15,240),('high texture',h[:,3:],15,240),('smooth',h[:,0],15,240)]:
  r=score(H,lo,hi); print(name,'best',round(gs[r.argmax()],4),'peak',round(r.max(),3),'near1.30',np.round(np.interp([1.29,1.294,1.296,1.298,1.299,1.3,1.301,1.302,1.304,1.306,1.31],gs,r),3))
report('real',R.targets())
yy,xx=np.mgrid[-7:9,-7:9]-.5;th=np.deg2rad(22)
k=np.exp(-.5*(((xx*np.cos(th)+yy*np.sin(th))/2.02)**2+((yy*np.cos(th)-xx*np.sin(th))/1.35)**2))
hs=R.fit_hr(32)
for g,noise in [(1.,0),(1.3,0),(1.3,.4)]:
 rng=np.random.RandomState(1984);ims=[]
 for h in hs:
  z=np.round(255*(h.astype(np.float32)/255)**g)
  y=cv2.filter2D(z,-1,k/k.sum())[2::4,2::4]
  ims.append((y+rng.normal(0,noise,y.shape)).round().clip(0,255).astype(np.uint8))
 report(str((g,noise)),ims)

