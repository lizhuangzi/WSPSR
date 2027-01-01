import cv2,numpy as np,torch
import resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def borders(im):
 x=R.to_t(im).mean(0)
 out=[]
 for z in [x,x.flip(0),x.T,x.T.flip(0)]:
  ds=z[:8,3:-3].diff(dim=0)
  dt=.5*(z[:7,4:-2]-z[:7,2:-4])
  # normalized by local joint derivative strength; exclude uniform borders
  n=(ds.abs()+dt.abs()).reshape(7,-1)
  L=n.shape[-1]//16*16
  scale=n[:,:L].reshape(7,-1,16).mean((0,2))
  ok=scale>.012
  if not ok.any(): out.append([float('nan')]*2);continue
  d=(ds[:,:L].abs().reshape(7,-1,16).mean(-1)/(scale+.003))
  q=(d[:,ok].mean(1))
  out.append([float(q[0]/q[2:6].mean()), float(q[1]/q[2:6].mean())])
 return np.array(out)
def report(ims):
 a=np.stack([borders(im) for im in ims])
 print(np.nanmean(a,0).T, 'se', (np.nanstd(a,0)/(len(a)**.5)).T)
 return a
print('target');print(report(R.targets())[:,:,0])
hs=R.fit_hr(32)
yy,xx=np.mgrid[-8:9,-8:9]; theta=np.deg2rad(21)
k=np.exp(-.5*(((xx*np.cos(theta)+yy*np.sin(theta))/2.1)**2+((yy*np.cos(theta)-xx*np.sin(theta))/1.25)**2))
for mode in [cv2.BORDER_REFLECT_101,cv2.BORDER_REFLECT,cv2.BORDER_REPLICATE]:
 ims=[cv2.filter2D(h,-1,k/k.sum(),borderType=mode) for h in hs]
 for offset in [0,1.5,3]:
  print(mode,offset)
  report([im[int(offset)::4,int(offset)::4] if offset!=1.5 else cv2.resize(im,None,fx=.25,fy=.25,interpolation=cv2.INTER_LINEAR) for im in ims])

import cv2,numpy as np,torch,torch.nn.functional as F
from scipy.optimize import least_squares
import resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=180)
rng=np.random.RandomState(55)
dev='cuda'; sz=48; margin=8
# Each image contributes equally many textured patches, neutralizing the prevalence of smooth sky.
def sample(images,scale,n):
 allp=[]
 for im in images:
  x=R.to_t(im).mean(0)
  p=sz*scale+(2*margin if scale==4 else 0)
  y=rng.randint(0,x.shape[0]-p+1,320)
  z=rng.randint(0,x.shape[1]-p+1,320)
  patches=torch.stack([x[i:i+p,j:j+p] for i,j in zip(y,z)])
  s=patches.std((1,2))
  chosen=(s>.027).nonzero()[:,0][:n]
  allp.append(patches[chosen])
 return torch.cat(allp)
src=sample(R.fit_hr(36),4,32); tgt=sample(R.targets(),1,96)
freq=torch.fft.fftfreq(sz,device=dev)
fy,fx=torch.meshgrid(freq,freq,indexing='ij')
rad=(fx.square()+fy.square()).sqrt()
ang=torch.atan2(fy,fx)
masks=[];rss=[];aidx=[]
for deg in range(0,180,15):
 sec=(ang-deg*np.pi/180).cos().abs()>np.cos(np.deg2rad(11))
 for r in [.125,.215,.31,.40,.475,.55,.62]:
  sel=(rad-r).abs()<.04
  mask=sel&sec
  if mask.sum()>=4:
   masks.append(mask.float()/mask.sum());rss.append(r);aidx.append(deg)
masks=torch.stack(masks).flatten(1).T.contiguous()
w=torch.hann_window(sz,device=dev)
def stats(x):
 p=torch.fft.fft2((x-x.mean((-2,-1),keepdim=True))*w*w[:,None]).abs().square()
 b=(p.flatten(1)@masks+.001).log10()
 return b.median(0).values.cpu().numpy()
inds=np.array(aidx); rs=np.array(rss)
def norm(b):
 return np.array([v-b[(inds==a)&(rs==.125)][0] for v,a in zip(b,inds)])
truth=norm(stats(tgt))
yy,xx=np.mgrid[-margin:sz*0+margin+4,-margin:margin+4].astype('float64')-1.5
def kernel(args,family):
 major,minor,theta=args[:3]; th=np.deg2rad(theta)
 x=xx*np.cos(th)+yy*np.sin(th); y=yy*np.cos(th)-xx*np.sin(th)
 normal=lambda z:np.exp(-.5*z*z)
 if family=='line':
  k=sum(normal((x-t)/minor)*normal(y/minor) for t in np.linspace(-major*1.68,major*1.68,41))
 else:
  k=normal(x/major)*normal(y/minor)
  if family=='area': k=sum(np.roll(k,(i,j),(0,1)) for i in [-1,0,1,2] for j in [-1,0,1,2])
  if family=='bic':
   # Centered cubic AA basis; shift half sample by constructing a discrete odd grid Gaussian separately.
   xx0,yy0=xx+1.5,yy+1.5
   x0=xx0*np.cos(th)+yy0*np.sin(th); y0=yy0*np.cos(th)-xx0*np.sin(th)
   g=normal(x0/major)*normal(y0/minor)
   def cubic(s):
    s=np.abs(s/4);return np.where(s<1,1.5*s**3-2.5*s*s+1,np.where(s<2,-.5*s**3+2.5*s*s-4*s+2,0))
   k=cv2.filter2D(cubic(xx)*cubic(yy),-1,g/g.sum(),anchor=(margin,margin),borderType=cv2.BORDER_CONSTANT)
 return k/k.sum()
def simulate(args,family):
 k=kernel(args,family)
 t=torch.as_tensor(k,device=dev,dtype=torch.float32)[None,None]
 y=F.conv2d(src[:,None],t,stride=4)[:,0]
 return norm(stats(y))
for family in ['gauss','area','line','bic']:
 def residual(a):
  sim=simulate(a,family)
  return np.r_[(sim-truth+a[3]*np.log10(rs/.125))[(rs>.125)],a[3]*.35]
 res=least_squares(residual,[2.0 if family!='bic' else 1.1,.9,22,0],bounds=([.24,.2,-10,-.7],[4,2.6,58,.7]),diff_step=[.018,.025,.015,.06],max_nfev=45)
 print(family,res.x,'rms',np.mean(res.fun**2)**.5,flush=True)
 for r in [.215,.31,.4,.475,.55,.62]:
  q=rs==r
  print(r,np.round((simulate(res.x,family)-truth+res.x[3]*np.log10(rs/.125))[q],2))


