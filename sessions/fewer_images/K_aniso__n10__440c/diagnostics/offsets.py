import torch, numpy as np
import resolve as R
np.set_printoptions(precision=3,suppress=True)
def reg(im):
 x=R.to_t(im)
 # cross-phase slopes, explicitly suppress wrapping and weight images equally
 v=x.unfold(1,48,32).unfold(2,48,32).reshape(3,-1,48,48)
 w=torch.hann_window(48,device='cuda')
 z=torch.fft.fft2((v-v.mean((-2,-1),keepdim=True))*w[:,None]*w)
 f=torch.fft.fftfreq(48,device='cuda')
 fy,fx=torch.meshgrid(f,f,indexing='ij')
 out=[]
 for i,j in [(0,1),(2,1)]:
  p=z[i]*z[j].conj()
  p=(p/(p.abs()+.000001)).mean(0)
  for d,e in [(fx,fy),(fy,fx)]:
   sel=(d>.12)&(d<.38)&(e.abs()<.10)
   out.append(float((torch.angle(p[sel])/(6.283*d[sel])).median()))
 return out
for name,ims in [('target',R.targets()),('bicubic',[R.bicubic(h) for h in R.fit_hr(16)])]:
 print(name,np.array([reg(im) for im in ims]))

