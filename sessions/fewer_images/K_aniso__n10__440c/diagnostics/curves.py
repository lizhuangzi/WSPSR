import torch,cv2,numpy as np
import resolve as R
def measure(im):
 x=R.to_t(im).permute(1,2,0)
 vals=[]
 for dist in [1,2,3]:
  allp=[]
  for a in [x,x.transpose(0,1)]:
   a,b,c=a[:,:-2*dist],a[:,dist:-dist],a[:,2*dist:]
   d=c-a
   length=d.square().sum(-1,keepdim=True)
   t=((b-a)*d).sum(-1,keepdim=True)/(length+1.e-12)
   base=a+d*t
   loss=b-base
   # tangent of the power-law mixing curve (forward exponent measured in log space)
   u=lambda v:v.clamp_min(.001).log()*v
   deriv=u(base)-(1-t)*u(a)-t*u(c)
   deriv-=d*(deriv*d).sum(-1,keepdim=True)/(length+1.e-12)
   strength=deriv.norm(dim=-1)
   k=(t[...,0]>.12)&(t[...,0]<.88)&(strength>.012)&(d.norm(dim=-1)>.1)&(base.amin(-1)>.015)&(loss.norm(dim=-1)<.12)
   ratio=(loss*deriv).sum(-1)/(strength.square()+1.e-12)
   allp.append(ratio[k])
  p=torch.cat(allp)
  vals.append([len(p),p.median().item() if len(p)>5 else np.nan])
 return vals
yy,xx=np.mgrid[-7:8,-7:8]; angle=np.pi/8
k=np.exp(-.5*(((xx*np.cos(angle)+yy*np.sin(angle))/2.15)**2+((yy*np.cos(angle)-xx*np.sin(angle))/1.35)**2))
k=k/k.sum()
def synth(h,g):
 im=cv2.filter2D(h.astype(np.float32),-1,k)[1::4,1::4]
 return np.uint8(np.clip(np.round(255*(im/255).clip(0,1)**g),0,255))
for lab,ims in [('target',R.targets())]+[(str(g),[synth(h,g) for h in R.fit_hr(32)]) for g in [1,1.25,1.5]]:
 v=np.array([measure(im) for im in ims])
 print(lab,'per', v[:10,:,1].round(2),'medians',np.nanmedian(v[:,:,1],axis=0),'n',v[:,:,0].sum(0))

