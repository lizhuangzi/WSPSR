import numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=190)
T=R.targets(); H=R.fit_hr(30)
def filt(a,k):
 k=k/k.sum(); n=len(k); left=(n-1)//2
 x=F.pad(a,(left,n-1-left,left,n-1-left),'reflect')
 x=F.conv2d(x,k.view(1,1,1,-1).repeat(3,1,1,1),groups=3,stride=(1,4))
 return F.conv2d(x,k.view(1,1,-1,1).repeat(3,1,1,1),groups=3,stride=(4,1))
def sig(a):
 x=R.to_t(a)[None]*255
 z=x[0].unfold(1,32,24).unfold(2,32,24).reshape(3,-1,32,32)
 z=z-z.mean((-1,-2),keepdim=True)
 win=torch.hann_window(32,device='cuda')
 f=torch.fft.rfft2(z*win[:,None]*win[None,:])
 fy=torch.fft.fftfreq(32,device='cuda')[:,None]; fx=torch.fft.rfftfreq(32,device='cuda')[None,:]
 v=[]
 for j in (0,2):
  s=f[j]*f[1].conj()
  s=s/(s.abs()+1e-5)
  for mask in ((fy.abs()<.1)&(fx>.16)&(fx<.42),(fx<.1)&(fy>.16)&(fy<.42)):
   v.append(float(torch.angle(s[:,mask].mean())))
 y=.299*x[:,0]+.587*x[:,1]+.114*x[:,2]
 yf=.299*f[0]+.587*f[1]+.114*f[2]
 p=yf.abs().square()
 fv=(fx.abs()+fy.abs())/2
 # axis & diagonals, normalized to lower freq and corrected for scene slope
 for axis in (True,False):
  u=torch.maximum(fx.abs(),fy.abs())
  mask=torch.minimum(fx.abs(),fy.abs())<=.07 if axis else (fx.abs()-fy.abs()).abs()<=.07
  bs=[p[:,mask&(u>=a/32)&(u<=(a+1)/32)].mean(1).clamp_min(.001) for a in (3,6,9,12,15)]
  for i in range(1,5): v.append(float((bs[i]/bs[i-1]).log10().median()))
 # edge profile of sharp isolated steps robust to orientation, tiny outer gradient
 ps=[]
 for g in (y[0],y[0].T):
  e=(g[:,1:]-g[:,:-1]).unfold(1,9,1)[1:-1]; c=e[:,:,4]; den=c.abs()+1e-4
  m=(den>15)&(e.abs().amax(2)<=den)&(e[:,:,[0,1,7,8]].abs().amax(2)<.09*den)&((c.roll(1,0)-c).abs()<.15*den)&((c.roll(-1,0)-c).abs()<.15*den)
  ep=e[m]/c[m][:,None]; ep=ep[(ep[:,3]>-.12)&(ep[:,5]>-.12)&((ep[:,2]+ep[:,6]).abs()<.23)]
  if len(ep):ps.append(ep)
 if ps:
  ep=torch.cat(ps); side=ep[:,3]+ep[:,5]
  v+=torch.quantile(side,torch.tensor([.05,.25,.5,.75],device='cuda')).tolist()
 else:v +=[np.nan]*4
 return v
s=np.arange(-9.5,10,1); abs_u=abs(s/4)
bc=(1.5*abs_u**3-2.5*abs_u**2+1)*(abs_u<=1)+(-.5*abs_u**3+2.5*abs_u**2-4*abs_u+2)*((abs_u>1)&(abs_u<=2))
tri=np.maximum(0,1-abs_u)
ks={'bic':bc,'linear':tri, 'area':(abs(s)<2).astype(float)}
for sigma in [1.5,1.8,2.,2.2,2.4,2.6,2.8]:
 ks['g'+str(sigma)]=np.exp(-s*s/(2*sigma**2))
for sigma in [1.,1.4,1.8]:
 t=np.arange(-5,6); b=np.exp(-t*t/(2*sigma**2)); ks['bg'+str(sigma)]=np.convolve(bc,b)
def report(name,v):
 v=np.asarray(v)
 print(name,np.round(np.nanmean(v,axis=0),3), 'SE',np.round(np.nanstd(v,axis=0)/len(v)**.5,3),flush=True)
 if name=='target': print('target shifts',v[:,:4],flush=True)
report('target',[sig(a) for a in T])
for name,k in ks.items():
 k=torch.tensor(k,device='cuda',dtype=torch.float)
 vs=[]
 for h in H:
  # even-length kernel is centered at 0.5 after symmetric padding: offset by one for correct x4 phase
  x=R.to_t(h)[None]
  x=F.pad(x,(0,2,0,2),'reflect')[:,:,1:,1:]
  a=R.to_img(filt(x,k)[0,:,:h.shape[0]//4,:h.shape[1]//4])
  vs.append(sig(a))
 report(name,vs)

