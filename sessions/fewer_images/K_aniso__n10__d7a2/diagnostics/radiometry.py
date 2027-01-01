import torch, math, numpy as np, time, resolve as R
import torch.nn as nn, torch.nn.functional as F
from infer import Est,bank,patches,P,N
from copy import deepcopy
torch.backends.cudnn.allow_tf32=True
torch.manual_seed(424)
np.set_printoptions(precision=2,suppress=True,linewidth=180)
B=64
xx=torch.arange(24,device='cuda')[None,:]-11.5
yy=xx.T
def generate(images,vals=None):
 b=B;g=8
 rnd=lambda: torch.rand(g,1,1,device='cuda').repeat_interleave(b//g,0)
 h=patches(images,N,b,aug=True)
 gamma=torch.exp(rnd()*1.06-.42)
 mix=.7+1.9*rnd()
 ns=1.05*rnd()**2
 if vals is not None: 
  gamma.fill_(vals[0]);mix.fill_(vals[1]);ns.fill_(vals[2])
 ax=1.8+.5*rnd();ay=1.02+.48*rnd();ang=.39+(rnd()-.5)*.20
 u=(xx*ang.cos()+yy*ang.sin())/ax;v=(yy*ang.cos()-xx*ang.sin())/ay
 k=torch.exp(-.5*(u*u+v*v))
 k=k/k.sum((1,2),keepdim=True)
 z=F.conv2d(h.pow(mix[:,None]).reshape(1,b*3,N,N),k[:,None].repeat_interleave(3,0),stride=4,groups=b*3).reshape(b,3,P,P)
 z=z.clamp(0,1).pow((gamma/mix)[:,None])+torch.randn_like(z)*ns[:,None]/255
 z=(z*255).round().clamp(0,255)/255
 return z,torch.cat([gamma[:,0].log(),(mix/gamma)[:,0].log(),ns[:,0]],1)
class Net(nn.Module):
 def __init__(self):
  super().__init__()
  self.f=Est().enc
  self.head=nn.Sequential(nn.Linear(256,192),nn.LayerNorm(192),nn.LeakyReLU(.2),nn.Linear(192,3))
 def forward(self,x,group=8):
  d=x-F.avg_pool2d(F.pad(x,(2,2,2,2),mode='reflect'),5,1)
  a=self.f(torch.cat([2*x-1,d*18,d/(d.square().mean((2,3),keepdim=True).sqrt()+.004)],1))
  rep=torch.cat([a.mean((2,3)),a.std((2,3))],1)
  return self.head(rep.reshape(-1,group,256).mean(1))
def report(m,H,T):
 with torch.no_grad():
  for case in [(1.,1.,0.),(1.35,1.,.25),(1.35,1.35,0.),(1.,2.2,.25),(1.65,1.,.3)]:
   rows=[]
   for a in H:
    v=torch.cat([m(generate([a],case)[0]) for _ in range(8)]).mean(0)
    rows.append(v)
   v=torch.stack(rows);v[:,:2]=v[:,:2].exp(); print('val',case, v.cpu().numpy())
  rows=[]
  for a in T:
   v=m(patches([a],P,480)).mean(0);v[:2]=v[:2].exp();rows.append(v)
  print('target',torch.stack(rows).cpu().numpy(),flush=True)
H=bank(R.fit_hr(40));T=bank(R.targets())
m=Net().cuda().to(memory_format=torch.channels_last);e=deepcopy(m)
opt=torch.optim.AdamW(m.parameters(),lr=.00075)
t=time.time()
for i in range(9500):
 with torch.no_grad(): x,y=generate(H[:32])
 loss=F.smooth_l1_loss(m(x),y[::8],beta=.20)
 opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 if i%5==0:
  with torch.no_grad():
   for p,q in zip(e.parameters(),m.parameters()):p.lerp_(q,.03)
 if i==5500:opt.param_groups[0]['lr']=.00035
 if i==8000:opt.param_groups[0]['lr']=.00015
 if (i+1)%2000==0:print(i+1,float(loss),time.time()-t,flush=True)
report(e,H[32:],T);torch.save(e.state_dict(),'work/radiometry.pt')

