import torch,numpy as np,resolve as R
import torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def measurements(img):
 v=R.to_t(img).clamp_min(.25/255)
 rows=[]
 for x in (v,v.transpose(1,2)):
  p=x.unfold(2,12,1).permute(1,2,0,3).reshape(-1,3,12)
  a,b=p[:,:,:4].mean(2),p[:,:,8:].mean(2)
  gap=(b-a).abs().amax(1)
  e=(p[:,:,:4]-a[:,:,None]).abs().amax((1,2))+(p[:,:,8:]-b[:,:,None]).abs().amax((1,2))
  m=(gap>.12)&(e<.15*gap)&((b-a).abs().gt(.065).sum(1)>=2)
  a,b,p,gap,e=a[m],b[m],p[m],gap[m],e[m]
  if not len(a):continue
  ix=torch.arange(len(a),device='cuda');j=(b-a).abs().argmax(1)
  ctr=p[:,:,4:8];ref=ctr[ix,j]
  # Extrapolate one channel from another under two candidate mixing laws.
  def curve(g):
   ag,bg=a**g,b**g
   t=(ref**g-ag[ix,j,None])/(bg[ix,j,None]-ag[ix,j,None])
   return (ag[:,:,None]+t[:,None,:]*(bg-ag)[:,:,None]).clamp_min(1e-8)**(1/g)
  c1=curve(1.); c075=curve(.75)
  leverage=(c075-c1)*255; res=(ctr-c1)*255
  frac=(ref-a[ix,j,None])/(b[ix,j,None]-a[ix,j,None]); valid=(frac>.10)&(frac<.90)
  width=(p[:,:,1:]-p[:,:,:-1]).abs()[ix,j].amax(1)/(gap+1e-5)
  for lev,qual,sharp in ((.7,.10,.25),(1.5,.10,.25),(1.5,.06,.4),(2.5,.10,.4),(2.5,.065,.45)):
   sel=(leverage.abs()>lev)&valid[:,None,:]&(e/gap<qual)[:,None,None]&(width>sharp)[:,None,None]
   rows.append((lev,qual,sharp,(res[sel]/leverage[sel]).cpu().numpy()))
 keys=[v[:3] for v in rows[:5]]
 r=[]
 for key in keys:
  vs=np.concatenate([v[3] for v in rows if v[:3]==key]);r.append((np.median(vs) if len(vs) else np.nan,len(vs),vs))
 return r
def score(name,images):
 vals=[measurements(a) for a in images]
 print(name)
 for j in range(5):
  med=np.array([a[j][0] for a in vals]);nn=np.array([a[j][1] for a in vals]);ok=nn>=15
  pool=np.concatenate([a[j][2] for a in vals])
  print(j,'n',nn.sum(),'scenes',ok.sum(),'all-edge median',np.median(pool),'equal scene median/mean/se',np.nanmedian(med[ok]),np.nanmean(med[ok]),np.nanstd(med[ok])/max(1,ok.sum()-1)**.5,'indiv',np.round(med[ok],2),flush=True)
H=[a[:a.shape[0]//8*8,:a.shape[1]//8*8] for a in R.fit_hr(38)]
src=open('work/degrade.py').read().replace('return filtered[:,0].round().clamp_(0,255).byte().permute(1,2,0).contiguous().cpu().numpy()', 'return filtered[:,0].permute(1,2,0).contiguous().cpu().numpy()')
ns={};exec(src,ns);D=ns['degrade']
def case(pre,post):
 arr=[]
 for h in H:
  f=255*(h.astype('float32')/255)**pre
  arr.append(np.rint(255*(D(f).clip(0,255)/255)**post).astype('uint8'))
 return arr
score('target',R.targets());score('plain',case(1,1));score('post1.3',case(1,1.3));score('pre1.3',case(1.3,1))

