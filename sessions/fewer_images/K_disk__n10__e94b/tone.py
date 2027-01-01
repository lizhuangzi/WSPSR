import numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=2,linewidth=180,suppress=True)
def inspect(imgs):
 top=[]; sens=[]; power=[]; chrom=[]; field=[]
 for a in imgs:
  x=R.to_t(a)[None]
  h,w=x.shape[-2:];u=torch.linspace(-1,1,w,device='cuda');v=torch.linspace(-1,1,h,device='cuda')
  r=(u[None,:]**2+v[:,None]**2)
  y=x.max(1).values[0]
  top.append([float(y[(r>=lo)&(r<hi)].max()*255) for lo,hi in zip([0,.1,.25,.5,.75,1,1.25,1.5],[.1,.25,.5,.75,1,1.25,1.5,2.1])])
  field.append(F.adaptive_max_pool2d(y[None,None],(6,6)).cpu().numpy()[0,0]*255)
  # slopes on positive versus negative side of clean steps, oriented dark to light.
  # normalize endpoint ratio of bright/dark, keep similar steepness and contrast
  y=(.299*x[0,0]+.587*x[0,1]+.114*x[0,2])*255
  groups=[[] for _ in range(3)]
  for im in (y,y.T):
   t=im.unfold(1,12,1)
   l=t[:,:,:3].mean(-1);h=t[:,:,-3:].mean(-1); dif=h-l;v=t[:,:,1:]-t[:,:,:-1]
   c=v[:,:,5];s=c/(dif+1e-6);nl=(t-l[:,:,None])/(dif[:,:,None]+1e-5)
   m=(dif.abs()>20)&(s>.38)&(s<.9)&(v.abs().amax(2)<=c.abs())&((t[:,:,:3].amax(2)-t[:,:,:3].amin(2))<.075*dif.abs())&((t[:,:,-3:].amax(2)-t[:,:,-3:].amin(2))<.075*dif.abs())&((nl[:,:,4]).abs()<.13)&((1-nl[:,:,7]).abs()<.13)
   frac=(torch.maximum(l,h)-torch.minimum(l,h))/(torch.maximum(l,h)+1)
   skew=(nl[:,:,5]-(1-nl[:,:,6]))*dif.sign()
   for j,(lo,hi) in enumerate([(.1,.4),(.4,.7),(.7,1.05)]):
    g=skew[m&(frac>lo)&(frac<hi)]
    if len(g):groups[j].append(g)
  sens.append([float(torch.cat(v).median()) if v else np.nan for v in groups])
 print('max radius',np.round(top,0));print('max-grid overall',np.max(field,0).astype('int'));print('step asymmetry',np.round(sens,2),'means',np.nanmean(sens,0))
inspect(R.targets());print('bic');inspect([R.bicubic(h) for h in R.fit_hr(30)])

