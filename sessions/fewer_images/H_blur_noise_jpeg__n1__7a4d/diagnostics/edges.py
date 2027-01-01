import torch, numpy as np, cv2
import torch.nn.functional as F
import resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=140)
def gray(a):
 x=R.to_t(a)*255
 return (.299*x[0]+.587*x[1]+.114*x[2])[None,None]
def stars(a):
 x=gray(a)
 peak=(F.max_pool2d(x,7,1,3)==x)
 ring=F.avg_pool2d(F.pad(x,(3,3,3,3),mode='reflect'),7,1)
 val=x-ring
 sel=(peak&(val>50))[0,0,4:-4,4:-4].nonzero()+4
 result=[]
 for i,j in sel.tolist():
    p=x[0,0,i-3:i+4,j-3:j+4]
    bg=(p[0].mean()+p[-1].mean()+p[:,0].mean()+p[:,-1].mean())/4
    pp=(p[2:5,2:5]-bg)/(p[3,3]-bg)
    if bg>p[3,3]-50: continue
    result.append([float(pp[1,0]+pp[1,2]),float(pp[0,1]+pp[2,1]),float(pp.mean()),float(p[3,3]-bg),i,j])
 return np.array(result).reshape(-1,6)
def step_width(a):
 # Use high-contrast, locally straight and monotone edges. Estimate edge width as
 # total jump divided by its largest derivative sampled in 0.1 pixel increments.
 x=gray(a)
 gx=F.pad((x[:,:,:,2:]-x[:,:,:,:-2])*.5,(1,1)); gy=F.pad((x[:,:,2:]-x[:,:,:-2])*.5,(0,0,1,1))
 mag=(gx.square()+gy.square()).sqrt()
 y,c=(mag[0,0,6:-6,6:-6]>17).nonzero(as_tuple=True)
 y,c=y+6,c+6
 v=torch.stack([gx[0,0,y,c],gy[0,0,y,c]],-1)/mag[0,0,y,c][:,None]
 loc=torch.stack([c,y],-1)
 coord=torch.arange(-4,4.01,.25,device=x.device)
 traj=loc[:,None,:]+v[:,None,:]*coord[None,:,None]
 traj=traj/torch.tensor([x.shape[-1]-1,x.shape[-2]-1],device=x.device)*2-1
 p=F.grid_sample(x,traj[None],mode='bilinear',align_corners=True)[0,0]
 jump=(p[:,-4:].mean(1)-p[:,:4].mean(1))
 grad=p[:,1:]-p[:,:-1]
 inside=(jump>55)&((grad.clip(max=0).sum(1).abs()/jump)<.095)&(grad.argmax(1)>=12)&(grad.argmax(1)<20)
 g=grad[inside]
 if not len(g): return np.zeros(0)
 return (jump[inside]/(g.max(1).values*4)).cpu().numpy()
def summary(a):
 s=stars(a)
 if len(s): ss=np.quantile(s[:,2],[.05,.25,.5,.75])
 else: ss=np.full(4,np.nan)
 e=step_width(a)
 es=np.quantile(e,[.05,.25,.5,.75]) if len(e) else np.full(4,np.nan)
 return len(s),ss,len(e),es
a=R.targets()[0]
print('target',summary(a))
s=stars(a)
print('isolated bright peaks minimum normalised 3x3 mean',s[s[:,2].argsort()[:12]])
def variants(h):
 yield degrade(h)
 # sensitivity of the statistics to a mild or strong extra HR-space blur
 for sigma in [1.4,3.0]:
    yield degrade(cv2.GaussianBlur(h,(0,0),sigma))
for i,h in enumerate(R.fit_hr(24)):
 h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
 vals=[summary(a) for a in variants(h)]
 print(i,'JPEG61+noise',(vals[0][0],vals[0][1],vals[0][2],vals[0][3]),'blur 1.4/3 edge',vals[1][3],vals[2][3],flush=True)

