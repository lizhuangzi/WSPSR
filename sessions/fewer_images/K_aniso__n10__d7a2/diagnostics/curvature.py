import numpy as np, torch, resolve as R
from degrade import _sample
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def measure(a):
 x=R.to_t(a)*255
 rows=[]
 for z in [x,x.transpose(1,2)]:
  v=[]
  for g in [1.,1.15,1.32,1.5]:
   lo=((z-.5).clamp(0,255)/255).pow(1/g)
   hi=((z+.5).clamp(0,255)/255).pow(1/g)
   for L,H in [(lo,hi),(1-hi,1-lo)]:
    c=L[:,:,1:-1]; side=H[:,:,:-2]*H[:,:,2:]
    d=(2*c.clamp_min(.000001).log()-side.clamp_min(1e-10).log())
    # Ignore small peak values, where half-code allowances dominate.
    m=(c>.045)&(c>.95*H[:,:,:-2])&(c>.95*H[:,:,2:])
    if m.sum()<50:v.extend([0]*4);continue
    best=d[m].topk(min(50,int(m.sum()))).values
    v.extend(np.round(best[[0,2,9,39]].cpu().numpy(),3))
  rows.append(v)
 return np.array(rows).reshape(2,4,2,4)
def show(name,ls):
 a=np.array([measure(x) for x in ls])
 print(name,'median: axes x,y, powers, bright/dark, rank=10',np.median(a,0)[:,:,:,2],flush=True)
 print('top across images',a.max(0)[:,:,:,0])
 print('by image x',a[:,0,:,:,2].reshape(len(ls),8))
T=R.targets();show('real',T)
for g in [1.,1.2,1.32,1.5]:
 ls=[R.to_img(_sample(R.to_t(a)[None])[0].pow(g/1.32)) for a in R.fit_hr(32)]
 show(str(g),ls)

