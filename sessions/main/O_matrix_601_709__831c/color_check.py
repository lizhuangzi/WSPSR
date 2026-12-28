import numpy as np, torch, resolve as R
from degrade import degrade
def per_image(im):
 x=R.to_t(im);n=80;z=x.unfold(1,n,40).unfold(2,n,40);w=torch.hann_window(n,device='cuda')
 p=torch.fft.fft2((z-z.mean((-2,-1),keepdim=True))*w[:,None]*w[None,:])
 f=torch.fft.fftfreq(n,device='cuda');v,u=torch.meshgrid(f,f,indexing='ij')
 mask=(torch.hypot(u,v)>.14)&(torch.hypot(u,v)<.43)
 u,v=u[mask],v[mask];z=p[...,mask].reshape(3,-1,len(u))
 spec=z.abs().square().mean(1)
 A=torch.stack((u,v),1)*2*np.pi; vals=[]
 for j in (0,2):
  cross=(z[j]*z[1].conj()).mean(0)
  coh=cross.abs()/(spec[j]*spec[1]).clamp_min(1e-15).sqrt()
  ok=coh>.75
  shift=torch.linalg.lstsq(A[ok],cross[ok].angle()).solution
  vals.extend(shift.tolist())
 return vals
def check():
 for name,ims in [('real',R.targets()),('model',[degrade(h[:len(h)//8*8,:h.shape[1]//8*8]) for h in R.fit_hr(30)])]:
  a=np.array([per_image(i) for i in ims])
  print(name,'phase slopes r-g x,y b-g x,y in LR pixels:',a.mean(0).round(4),'SE',(a.std(0)/len(a)**.5).round(4),flush=True)

