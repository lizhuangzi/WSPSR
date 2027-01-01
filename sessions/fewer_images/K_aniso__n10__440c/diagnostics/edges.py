import torch, torch.nn.functional as F, numpy as np, cv2
import resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=170)
hs=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for h in R.fit_hr(28)]
def edges(im):
 g=R.to_t(im).mean(0)*255
 samples=[]
 for yy in [g,g.T]:
  v=F.avg_pool2d(yy[None,None],(5,1),1)[0,0]
  p=v.unfold(1,10,1)
  # first and last 3 should be relatively flat, edge in center, aligned along 5 rows
  jump=p[:,:,-2:].mean(-1)-p[:,:,:2].mean(-1)
  n=(p-p[:,:,:2].mean(-1,keepdim=True))/(jump[:,:,None]+1e-8)
  d=n[:,:,1:]-n[:,:,:-1]
  dy=(yy[4:,4:-5]-yy[:-4,4:-5]).abs()+(yy[4:,5:-4]-yy[:-4,5:-4]).abs()
  keep=(jump.abs()>24)&(dy<.4*jump.abs())&(d[:,:,4]==d.max(-1).values)&(d[:,:,:2].abs().amax(-1)<.065)&(d[:,:,-2:].abs().amax(-1)<.065)&(n[:,:,4]>.00)&(n[:,:,4]<.5)
  samples.append(n[keep])
 return torch.cat(samples)
def report(ims):
 groups=[edges(i) for i in ims]
 for p in groups[:10]:
  if len(p)>10: print(len(p),torch.quantile(p[:,5]-p[:,4],torch.tensor([.5,.9,.99],device='cuda')).cpu().numpy(),end=';')
 print()
 p=torch.cat(groups)
 for lo,hi in [(.0,.1),(.1,.2),(.2,.35),(.35,.50)]:
  x=p[(p[:,4]>lo)&(p[:,4]<hi)]
  top=x[(x[:,5]-x[:,4])>torch.quantile(x[:,5]-x[:,4],.9)]
  print('max slope edge',len(top),top.median(0).values.cpu().numpy())
for model in ['target','bicubic','area','gauss1.6','gauss2.0','linear']:
 print(model)
 if model=='target': a=R.targets()
 elif model=='bicubic': a=[R.bicubic(h) for h in hs]
 elif model=='area': a=[cv2.resize(h,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA) for h in hs]
 else:
  s={'gauss1.6':1.6,'gauss2.0':2.,'linear':0}[model]
  a=[cv2.resize(cv2.GaussianBlur(h,(0,0),s) if s else h,None,fx=.25,fy=.25,interpolation=cv2.INTER_LINEAR) for h in hs]
 report(a)

