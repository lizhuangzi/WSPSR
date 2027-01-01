import cv2,numpy as np,torch,resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,linewidth=180,suppress=True)
T=R.targets()
B=[R.bicubic(h) for h in R.fit_hr(38)]
def pos(a):
 x=R.to_t(a)*255
 h,w=x.shape[-2:]
 u=torch.linspace(-1,1,w,device='cuda')[None];v=torch.linspace(-1,1,h,device='cuda')[:,None]
 r=u*u+v*v
 y=x.mean(0)
 return np.array([[float(y[r<.25].mean()),float(y[r>1.2].mean()),float(y.mean())],[float(y[r<.25].quantile(.95)),float(y[r>1.2].quantile(.95)),float(y.quantile(.95))]])
for group in [T,B]:
 p=np.array([pos(a) for a in group]);print('radial',p.mean(0),'ratios',np.round(p[:,1,1]/p[:,1,0],2))
q=[]
for a in T:
 x=R.to_t(a)*255
 y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
 n=torch.arange(8,device='cuda')
 d=torch.cos(n[:,None]*(n[None]+.5)*np.pi/8)*.5
 d[0]/=2**.5
 z=(d@(y-128).unfold(0,8,8).unfold(1,8,8).contiguous()@d.T).reshape(-1,8,8)
 scores=[]
 t=torch.tensor([[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],[14,13,16,24,40,57,69,56]],device='cuda')
 for Q in range(35,48):
  s=((t*(5000//Q)+50)//100).clamp(1,255)
  zz=z[:,:3]
  scores.append(float((torch.cos(2*np.pi*zz/s)*(zz.abs()>4)).sum()/(zz.abs()>4).sum()))
 q.append(scores)
print('Q35..47',np.array(q))
def tile(a):
 h,w=a.shape[:2]
 s=min(216/w,146/h)
 im=cv2.resize(a,(int(w*s),int(h*s)),interpolation=cv2.INTER_AREA)
 out=np.full((148,218,3),180,np.uint8)
 out[:im.shape[0],:im.shape[1]]=im
 return out
cv2.imwrite('montage.jpg',np.vstack([np.hstack([tile(a) for a in row]) for row in [T[:5],T[5:],B[:5],B[5:10]]])[:,:,::-1])

