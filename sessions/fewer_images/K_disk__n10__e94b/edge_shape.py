"""An independent single-channel check of radiometric shape on short straight edges."""
import numpy as np,torch,torch.nn.functional as F,resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def stats(img):
 x=R.to_t(img)*255
 acc=[[] for _ in range(4)]
 for v in (x,x.transpose(1,2)):
  # Six parallel scans must cross a single reasonably straight transition.
  a=v.unfold(1,6,3).unfold(2,12,3).reshape(-1,6,12)
  l=a[:,:,:3].mean(2);r=a[:,:,-3:].mean(2);positive=(r-l).mean(1)>0
  a=torch.where(positive[:,None,None],a,a.flip([2]))
  l=a[:,:,:3].mean(2);r=a[:,:,-3:].mean(2);d=r-l
  noise=(a[:,:,:3]-l[:,:,None]).abs().amax(2)+(a[:,:,-3:]-r[:,:,None]).abs().amax(2)
  mask=(d.amin(1)>20)&((noise/(d+1)).mean(1)<.09)&(d.std(1)/(d.mean(1)+1)<.19)
  a,l,r,d=a[mask],l[mask],r[mask],d[mask]
  if not len(a):continue
  c=((a-l[:,:,None])/d[:,:,None]).clamp(0,1)
  # subpixel crossings at five fractions; require a near-monotone single step.
  q=torch.tensor([.10,.25,.50,.75,.90],device='cuda')
  i=(c[:,:,:,None]>=q).int().argmax(2).clamp(1,11)
  hi=c.gather(2,i);lo=c.gather(2,i-1)
  pos=i-1+((q-lo)/(hi-lo).clamp_min(1e-5)).clamp(0,1)
  mid=pos[:,:,2];t=torch.arange(6,device='cuda')-2.5
  slope=(mid*t).sum(1)/t.square().sum()
  err=(mid-mid.mean(1)[:,None]-t*slope[:,None]).square().mean(1).sqrt()
  width=(pos[:,:,-1]-pos[:,:,0]).mean(1)
  m=(err<.25)&(slope.abs()<.7)&(width<3.3)&(width>1.1)&((c[:,:,:-1]-c[:,:,1:]).amax((1,2))<.14)
  frac=(d/(r+1)).mean(1)
  # Negative means more spatial extent between the dark endpoint and the midpoint.
  asym=((pos[:,:,-1]+pos[:,:,0]-2*pos[:,:,2]).mean(1)/width)
  for j,(lo,hi) in enumerate([(.15,.45),(.45,.75),(.75,.9),(.9,1.001)]):
   acc[j].append(asym[m&(frac>=lo)&(frac<hi)].cpu().numpy())
 return [np.concatenate(v) if v else np.array([]) for v in acc]
def report(name,ims):
 vv=[stats(v) for v in ims]
 print(name)
 for j in range(4):
  ns=np.array([len(v[j]) for v in vv]);m=np.array([np.median(v[j]) if len(v[j])>=12 else np.nan for v in vv]);p=np.concatenate([v[j] for v in vv])
  print(j,'counts',len(p),'pooled/equal scene median and mean',np.round([np.median(p),np.nanmedian(m),np.nanmean(m)],4),'SE',round(np.nanstd(m)/np.isfinite(m).sum()**.5,4),flush=True)
H=[a[:a.shape[0]//8*8,:a.shape[1]//8*8] for a in R.fit_hr(38)]
src=open('work/degrade.py').read().replace('return filtered[:,0].round().clamp_(0,255).byte().permute(1,2,0).contiguous().cpu().numpy()', 'return filtered[:,0].permute(1,2,0).contiguous().cpu().numpy()')
ns={};exec(src,ns);D=ns['degrade']
report('real',R.targets())
for g in (.80,1.,1.30,1.55):
 report(str(g),[np.rint(255*(D(h).clip(0,255)/255)**g).astype('uint8') for h in H])

