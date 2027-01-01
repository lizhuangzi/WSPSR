import numpy as np, torch,torch.nn.functional as F,cv2
import resolve as R
np.set_printoptions(precision=2,suppress=True,linewidth=170)
def stat(im):
 x=R.to_t(im)
 x=torch.stack([x.mean(0),x[0]-x[1],x[2]-x[1]])
 res=[]
 for j in range(2):
  if j: x=x.transpose(1,2)
  for order in [1,2]:
   d=x.diff(n=order,dim=-1)
   p=d.unfold(1,16,16).unfold(2,16,16).reshape(3,-1,16,16)
   energy=p.abs().mean(-2).reshape(3,-1,4,4).mean(-2)
   v=(energy+.0008)/(energy.mean(-1,keepdim=True)+.0008)
   res.append(v.mean(1).cpu().numpy()*100-100)
 return np.stack(res)
def report(lab,ims,verbose=False):
 a=np.stack([stat(im) for im in ims])
 print(lab,'profile',a.mean(0),'se',a.std(0)/len(a)**.5)
 if verbose: print('all image luma odd / even bias', (a[:,:,0,::2]-a[:,:,0,1::2]).mean(-1))
hs=R.fit_hr(35)
report('targets',R.targets(),True)
report('bicubic',[R.bicubic(h) for h in hs])
for off in [0,1,1.5,2]:
 ims=[]
 for h in hs:
  q=cv2.GaussianBlur(h,(13,13),1.7,1.7)
  im=q[int(off)::4,int(off)::4] if off!=1.5 else cv2.resize(q,None,fx=.25,fy=.25,interpolation=cv2.INTER_LINEAR)
  ims.append(im)
 report('gauss off '+str(off),ims)

