import numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def sig(a):
 x=R.to_t(a)*255
 y=.299*x[0]+.587*x[1]+.114*x[2]
 p=y.unfold(0,32,16).unfold(1,32,16).reshape(-1,32,32)
 win=torch.hann_window(32,device='cuda')
 f=torch.fft.fft2(p*win*win[:,None]); pow=f.abs().square().clamp_min(1e-14)
 fx=torch.fft.fftfreq(32,device='cuda')[None,:]*32; fy=fx.T
 # ratios using relatively textured patches, normalize per patch then average. Angular asymmetry.
 rings=[]
 for lo,hi in [(3,5),(6,8),(9,11),(12,14),(15,17),(18,21)]:
  r=(fx**2+fy**2).sqrt(); q=(r>=lo)&(r<hi)
  bins=[]
  for angle in range(0,180,15):
   ang=torch.atan2(fy,fx)*180/np.pi
   m=q&(((ang-angle+90)%180-90).abs()<14)
   bins.append((pow[:,m].mean(-1)+.01).log10())
  rings.append(torch.stack(bins,1))
 v=torch.stack(rings,1)
 textured=pow[:,(fx**2+fy**2>90)].mean(-1)>12
 v=v[textured].median(0).values
 # color cross spectrum, phase near pi with strong correlations
 f=torch.fft.fft2(x*torch.hann_window(x.shape[-1],device='cuda')*torch.hann_window(x.shape[-2],device='cuda')[:,None])
 c=f[[0,2]]*f[1].conj();cp=c/(c.abs()+1.e-5)
 peak=torch.fft.ifft2(cp).real.roll((2,2),(-1,-2))[:,:5,:5]
 return v.cpu().numpy(),peak.cpu().numpy()
for data in [R.targets(),[R.bicubic(h) for h in R.fit_hr(32)]]:
 z,p=zip(*(sig(a) for a in data))
 z=np.array(z); print('mean',np.nanmean(z-z[:,0].mean(-1)[:,None,None],axis=0));print('last ring by image',(z[:,4]-z[:,2]).round(2)); print('peak per color',np.mean(p,axis=0))

