import math, time, numpy as np, torch, resolve as R
import torch.nn.functional as F
from infer import Est,patches,bank,P,N,basis
from copy import deepcopy
from torch import nn
torch.manual_seed(520)
np.set_printoptions(precision=2,suppress=True)
B=64;K=4
f=torch.fft.rfftfreq(24,device='cuda')[None,None,:]
t=torch.fft.fftfreq(24,device='cuda')[None,:,None]
def make(H,kind=None):
 b=B;field=lambda:torch.rand((b,1,1),device='cuda')
 k=torch.randint(0,4,(b,),device='cuda') if kind is None else torch.full((b,),kind,device='cuda')
 ax=1.91+.38*field();ay=1.17+.24*field();ang=.395+.12*(field()-.5)
 u=f*ang.cos()+t*ang.sin();v=t*ang.cos()-f*ang.sin()
 box=((k==1)|(k==3))[:,None,None]
 motion=(k>=2)[:,None,None]
 s=(ay.square()-1.25*box).clamp_min(.03); extra=ax.square()-ay.square()
 g=torch.exp(-2*math.pi**2*s*(u*u+v*v))
 g=g*torch.where(motion,torch.sinc((12*extra).sqrt()*u),torch.exp(-2*math.pi**2*extra*u*u))
 # corner "point" model approximates true centered continuous Gaussian,
 # using a centered delta phase in the Fourier domain.
 phase=torch.exp((-2j*math.pi*11.5)*(f+t))
 tr=torch.where(box,torch.fft.rfft2(basis[1]),phase)
 kern=torch.fft.irfft2(g*tr,s=(24,24))
 h=patches(H,N,b,aug=True)
 mix=.85+.55*field();ga=.91+.75*field()
 z=F.conv2d(h.pow(mix[:,None]).reshape(1,3*b,N,N),kern[:,None].repeat_interleave(3,0),stride=4,groups=3*b).reshape(b,3,P,P)
 z=(z.clamp_min(0).pow((ga/mix)[:,None])*255+torch.randn_like(z)*(.65*field()**2)[:,None]).round().clamp(0,255)/255
 return z,k
H=bank(R.fit_hr(40));T=bank(R.targets());m=Est().cuda().to(memory_format=torch.channels_last)
m.pred[-1]=nn.Linear(160,4).cuda()
e=deepcopy(m);opt=torch.optim.AdamW(m.parameters(),lr=.0007)
for i in range(8000):
 with torch.no_grad():x,y=make(H[:32])
 loss=F.cross_entropy(m(x),y)
 opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 if i%5==0:
  with torch.no_grad():
   for p,q in zip(e.parameters(),m.parameters()):p.lerp_(q,.025)
 if i==5200:opt.param_groups[0]['lr']=.00032
 if (i+1)%2000==0:print(i+1,float(loss),flush=True)
with torch.no_grad():
 for c in range(4):
  a=[]
  for img in H[32:]:
   v=torch.cat([e(make([img],c)[0]) for j in range(7)])
   a.append(v.log_softmax(1).mean(0))
  print('val',c,torch.stack(a).cpu().numpy())
 print('real',torch.stack([e(patches([a],P,768)).log_softmax(1).mean(0) for a in T]).cpu().numpy())


