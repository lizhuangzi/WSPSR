"""Estimate response curvature from cross-channel mixing at isolated color edges."""
import torch,torch.nn.functional as F,numpy as np,resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=160)
G=np.linspace(.55,2.5,40)
def profile(img):
 x=R.to_t(img).clamp_min(.25/255)
 groups=[]
 for v in (x,x.transpose(1,2)):
  p=v.unfold(2,10,1).permute(1,2,0,3).reshape(-1,3,10)
  a=p[:,:,:3].mean(2); b=p[:,:,7:].mean(2);d=b-a
  e=((p[:,:,:3]-a[:,:,None]).abs().amax((1,2))+(p[:,:,7:]-b[:,:,None]).abs().amax((1,2)))
  # Two channels must be informative; the endpoint ratios must differ enough to
  # distinguish power-law curvature from a common scalar mixing fraction.
  ratios=(b/a).log()
  good=d.abs()>.09
  varied=(ratios.masked_fill(~good,-10).amax(1)-ratios.masked_fill(~good,10).amin(1))>.35
  m=(good.sum(1)>=2)&(e<.037)&(e<.14*d.abs().amax(1))&varied
  if m.any():
   groups.append((a[m],b[m],p[m][:,:,3:7]))
 if not groups:return np.full(len(G),np.nan),0
 a,b,c=[torch.cat([v[j] for v in groups]) for j in range(3)]
 width=(b-a).abs().amax(1)
 # Compare errors in original code values, mapping two channels through the
 # mixing fraction inferred from the channel with the greatest endpoint span.
 j=(b-a).abs().argmax(1); ix=torch.arange(len(a),device='cuda')
 ref=c[ix,j]; frac=(ref-a[ix,j,None])/(b[ix,j,None]-a[ix,j,None])
 transition=(frac>.08)&(frac<.92)
 valid=((b-a).abs()>.07)&(torch.arange(3,device='cuda')[None,:]!=j[:,None])
 mask=valid[:,:,None]&transition[:,None,:]
 if mask.sum()<5:return np.full(len(G),np.nan),int(mask.sum())
 out=[]
 for g in G:
  ag,bg=a**g,b**g
  alpha=((ref**g-ag[ix,j,None])/(bg[ix,j,None]-ag[ix,j,None])).clamp(0,1)
  obs=(ag[:,:,None]+alpha[:,None,:]*(bg-ag)[:,:,None]).clamp_min(1e-9)**(1/g)
  err=(obs-c).abs()[mask]*255
  out.append(float(torch.log1p(err.square()).mean()))
 return np.array(out),int(mask.sum())
def assess(name,ims):
 v=[profile(a) for a in ims];n=np.array([p[1] for p in v]);v=np.stack([p[0] for p in v]);m=n>=30
 curve=np.nanmean(v[m]-v[m,9,None],0)
 print(name,'counts',n,'per image opt',[round(G[np.argmin(row)],2) if np.isfinite(row).all() else None for row in v], 'pooled opt',G[np.argmin(curve)],'cost curve',curve[::3].round(3),flush=True)
H=[a[:a.shape[0]//8*8,:a.shape[1]//8*8] for a in R.fit_hr(32)]
assess('target',R.targets())
def data(power):
 o=[]
 for h in H:
  y=degrade(h);o.append(np.rint(255*(y.astype(np.float32)/255)**power).astype(np.uint8))
 return o
for p in (.72,1.,1.35):
 assess('control power '+str(p),data(p))

