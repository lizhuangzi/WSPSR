import numpy as np,cv2,torch,torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def estimate(im):
 x=R.to_t(im)
 p=x.unfold(1,8,8).unfold(2,8,8).reshape(3,-1,8,8)
 m=p.mean((-1,-2))
 # second differences remove illumination gradients; retain correlated fine luminance structure
 d=torch.cat([p.diff(n=2,dim=2).flatten(2),p.diff(n=2,dim=3).flatten(2)],-1)
 d=d-d.mean(-1,keepdim=True)
 s=d.square().mean(-1).sqrt()
 out=[]
 for i,j in [(0,1),(1,2),(0,2)]:
  c=(d[i]*d[j]).mean(-1)/(s[i]*s[j]+1e-12)
  ratio=torch.log((m[i]+1e-5)/(m[j]+1e-5))
  ok=(ratio.abs()>.32)&(m[i]>.04)&(m[j]>.04)&(m[i]<.95)&(m[j]<.95)&(s[i]>.01)&(s[j]>.01)
  beta=torch.log((s[i]+1e-5)/(s[j]+1e-5))/(ratio+1e-8)
  out.append(torch.stack([beta[ok],c[ok]],1))
 return torch.cat(out)
def report(lab,ims):
 vals=[estimate(im) for im in ims]
 for lim in [.92,.97,.99,.995]:
  rows=[v[v[:,1]>lim,0] for v in vals]
  p=torch.cat(rows)
  def summarize(q):
   if len(q)<8:return (len(q),np.nan,np.nan)
   vals=torch.linspace(-.6,1.3,191,device='cuda'); dens=(-(vals[:,None]-q[None])**2/.035**2).exp().sum(1)
   return (len(q),round(float(q.median()),2),round(float(vals[dens.argmax()]),2))
  print(lab,lim,summarize(p),[summarize(v) for v in rows[:12]])
yy,xx=np.mgrid[-8:9,-8:9]; t=np.deg2rad(21)
k=np.exp(-.5*(((xx*np.cos(t)+yy*np.sin(t))/2.12)**2+((yy*np.cos(t)-xx*np.sin(t))/1.25)**2))
def model(h,g):
 x=cv2.filter2D(h.astype(np.float32),-1,k/k.sum())[1::4,1::4]
 return (255*(x.clip(0,255)/255)**g).round().astype(np.uint8)
report('target',R.targets())
for gamma in [1.,1.25,1.5]:
 report(str(gamma),[model(h,gamma) for h in R.fit_hr(35)])

