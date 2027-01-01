import numpy as np, torch, resolve as R
from degrade import _sample, TONE_POWER
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def analyze(a):
 x=R.to_t(a).permute(1,2,0)
 rows=[]
 for z in [x,x.transpose(0,1)]:
  s=z.unfold(1,8,1).permute(0,1,3,2)
  l=s[...,:2,:].mean(-2);r=s[...,-2:,:].mean(-2);d=r-l
  flat=(s[...,0,:]-s[...,1,:]).abs().amax(-1)+(s[...,-1,:]-s[...,-2,:]).abs().amax(-1)
  strong=(d.abs().sort(-1).values[...,1]>.07)&(flat<d.abs().amax(-1)*.15)
  q=s[strong];l=l[strong];r=r[strong];d=d[strong]
  if not len(q):continue
  delta=d.abs().amax(-1).clamp_min(.01)
  j=d.abs().argmax(-1)
  idx=torch.arange(len(j),device='cuda')
  m=q[:,2:-2,:];w=r-l
  def pred(e):
   L=l.clamp_min(.0005).pow(e);Rr=r.clamp_min(.0005).pow(e)
   D=Rr-L
   alpha=(m[idx,:,j].clamp_min(.0005).pow(e)-L[idx,j,None])/D[idx,j,None]
   return (L[:,None,:]+alpha[:,:,None]*D[:,None,:]).clamp_min(.000001).pow(1/e)
  alpha=(m[idx,:,j]-l[idx,j,None])/d[idx,j,None]
  mask=(alpha>.12)&(alpha<.88)
  # Use derivative of edge interpolation about the straight RGB segment.
  straight=pred(1.0)
  deriv=(pred(1.06)-pred(.94))/.12
  e=(m-straight)
  grad=(deriv*e).sum(-1);norm=deriv.square().sum(-1)
  # normalized change required in exponent, downweight outliers
  informative=mask & (norm.sqrt()>.012) & (e.square().sum(-1).sqrt()<delta[:,None]*.20)
  qq=(grad/norm.clamp_min(.0000001))[informative].clamp(-3,3)
  rows.append(qq)
 if not rows:return [0,np.nan,np.nan]
 z=torch.cat(rows)
 if not len(z):return [0,np.nan,np.nan]
 return [len(z),float(z.median())+1,float(z.clamp(-.9,.9).mean())+1]
sets={'target':R.targets()}
for g in [1.,1.25,1.55]:
 ls=[]
 for a in R.fit_hr(32):
  ls.append(R.to_img(_sample(R.to_t(a)[None])[0].pow(g/TONE_POWER)))
 sets[str(g)]=ls
for name,arr in sets.items():
 v=np.array([analyze(a) for a in arr])
 print(name,v,'median n>100',np.median(v[v[:,0]>100,1:],axis=0),flush=True)


