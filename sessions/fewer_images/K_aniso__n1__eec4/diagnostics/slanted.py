import torch, numpy as np
import torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=2,suppress=True,linewidth=180)
a=R.targets()[0].astype(float)
def slant(a, rows, xbounds):
 p=a[rows[0]:rows[1],xbounds[0]:xbounds[1]]
 yy=np.arange(len(p))
 red=p[:,:,0]
 ix=np.abs(np.diff(red,axis=1)).argmax(1)
 # Robust fit an affine step trajectory, give pixel-row subpixel phases from all rows.
 for trial in [0]:
  best=[]
  for j in range(0,len(p)-8,4):
   for k in range(j+8,len(p),6):
    line=ix[j]+(ix[k]-ix[j])/(k-j)*(yy-j)
    inl=np.where(abs(ix-line)<1.1)[0]
    if len(inl)>len(best):best=inl
  for _ in range(3):
   coef=np.polyfit(yy[best],ix[best]+.5,1);cx=np.polyval(coef,yy)
   best=np.where(abs(cx-ix-.5)<1.15)[0]
 q=red[best];cent=cx[best]
 left=(q[:,0].mean()<q[:,-1].mean()); sign=1 if left else -1
 axis=(np.arange(q.shape[1])[None]-cent[:,None])*sign
 edges=np.arange(-3,3.01,.25)
 prof=[]
 for c in range(3):
  z=p[best,:,c]
  # Extrapolate fore/background from near-boundary strips. Normalize each ray.
  far=np.argmin(abs(axis+3),axis=1);near=np.argmin(abs(axis-2.5),axis=1);bi=np.arange(len(z))
  lo=z[bi,far];hi=z[bi,near]; delta=hi-lo
  m=abs(delta)>10
  if not m.any():continue
  v=(z-lo[:,None])/(delta[:,None]+1e-7)
  vv=[]
  for t in edges:
   u=v[m][abs(axis[m]-t)<.15]
   vv.append(np.median(u) if len(u)>1 else np.nan)
  prof.append(np.round(vv,2))
 print(rows,xbounds,'coef',coef,'#',len(best),'sign',sign,'prof',np.array(prof))
for rows,bounds in [((188,290),(66,81)),((188,290),(83,101)),((185,295),(417,435)),((185,295),(438,455))]:
 slant(a,rows,bounds)
# general direction: sample diagonal edge in transposed image using tight dynamic window
def profiles(a, rows, guess, sign):
 yy=np.arange(*rows);cx=guess[0]+guess[1]*(yy-rows[0]);x0=cx.astype(int)-5
 z=a[yy[:,None],x0[:,None]+np.arange(13)]
 ix=z[:,:,0].__getitem__((slice(None),slice(1,None)))-z[:,:-1,0]
 peak=(ix*sign).argmax(1)
 for _ in range(3):
  mask=abs(x0+peak+.5-cx)<2.
  c=np.polyfit(yy[mask]-rows[0],(x0+peak+.5)[mask],1);cx=np.polyval(c,yy-rows[0])
 print('edge trajectory',rows,guess,sign,c, sum(mask))
 axis=(x0[:,None]+np.arange(13)-cx[:,None])*sign
 for j in range(3):
  v=z[:,:,j]; m=mask
  def sample(t):
   return v[np.arange(len(v)),abs(axis-t).argmin(1)]
  lo=sample(-3);hi=sample(2)
  m=m&(abs(hi-lo)>12)
  if not m.any():continue
  val=(v-lo[:,None])/(hi[:,None]-lo[:,None]+1.e-6)
  print('channel',j,'abs contrast',np.median(hi[m]-lo[m]),np.round([np.median(val[m][abs(axis[m]-t)<.12]) if (abs(axis[m]-t)<.12).sum()>0 else np.nan for t in np.arange(-2,2.51,.25)],2))
for param in [((177,297),(69,.071),1),((177,297),(85,.071),-1),((120,178),(163,.68),-1),((112,171),(154,.68),1),((106,170),(134,.055),-1),((105,165),(116,-.057),1)]:
 p=a if param[0][0]==177 else np.swapaxes(a,0,1)
 profiles(p,*param)
# saturated-red dip near positive contrasts, against flat sky
t=R.to_t(R.targets()[0])[None,:1]*255.
for size in [3,5,7]:
 local=F.max_pool2d(t,size,1,size//2)
 for th in [5,20,50,90]:
  vals=t[(local>th)&(t<3)]
  print(size,th,'near-edge hist',torch.bincount(vals.long(),minlength=3).tolist())

