"""Calibrate a blind estimate of attenuation against generic images of known degradation."""
import math, torch, numpy as np, resolve as R, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(407);rng=np.random.RandomState(407)
torch.backends.cudnn.allow_tf32=True
dev='cuda'
D=24; patch=32
p=torch.arange(D,device=dev).float()-(D-1)/2
yy,xx=torch.meshgrid(p,p,indexing='ij')
xi=xx+.5;yi=yy+.5
def cubic(p):
 u=(p/4).abs()
 return torch.where(u<=1,1.5*u**3-2.5*u**2+1,torch.where(u<2,-.5*u**3+2.5*u**2-4*u+2,0))
base=cubic(yy)*cubic(xx);base/=base.sum()
box=(xx.abs()<2)&(yy.abs()<2);box=box.float()/16
def kernels(params):
 # x/y denote principal-axis SD in high-resolution pixels.
 sx,sy,theta,kind=params.T[:,:,None,None]
 gauss=lambda x,y: torch.exp(-.5*(((x*theta.cos()+y*theta.sin())/sx)**2+((y*theta.cos()-x*theta.sin())/sy)**2))
 direct=gauss(xx,yy)
 blur=gauss(xi,yi)
 kb=torch.where(kind<1.5,base,box)
 conv=torch.fft.irfft2(torch.fft.rfft2(kb)*torch.fft.rfft2(torch.roll(blur,(-(D//2-1),)*2,(-2,-1))),s=(D,D))
 k=torch.where(kind<.5,direct,conv)
 return k/k.sum((1,2),keepdim=True)
freqs=[.2,.35,.49]
angles=[0,45,90,135]
basis=torch.stack([torch.cos(2*math.pi*(f/4)*(xx*math.cos(math.radians(a))+yy*math.sin(math.radians(a)))) for a in angles for f in freqs])
def response(k):
 return (k.flatten(1)@basis.flatten(1).T).abs().clamp_min(.002).log()*(-1.)
def draw(b):
 scales=rng.uniform(.58,3.75,(b,2))
 kind=rng.choice([0,1,2],size=b,p=[.45,.38,.17])
 scale=scales-(kind>0)[:,None]*.52
 return torch.tensor(np.c_[scale,rng.uniform(0,math.pi,b),kind],device=dev,dtype=torch.float32)
def img_t(a):
 x=R.to_t(a);return (((x[0]*.299+x[1]*.587+x[2]*.114)*255).round().byte())
data=list(map(img_t,R.fit_hr(40)))
tar=img_t(R.targets()[0])
def patches(images,N,width):
 out=[]
 for j in range(N):
  im=images[rng.randint(len(images))]
  y,x=[rng.randint(dim-width+1) for dim in im.shape]
  h=im[y:y+width,x:x+width]
  if rng.rand()<.5:h=h.T
  if rng.rand()<.5:h=h.flip((0,))
  out.append(h)
 return torch.stack(out).float()
def make(images,params):
 k=kernels(params)
 x=patches(images,len(k),4*(patch-1)+D)
 res=F.conv2d(x[None],k[:,None],stride=4,groups=len(k))[0]
 return res.round().clamp(0,255),response(k)
class Regress(nn.Module):
 def __init__(self):
  super().__init__()
  layers=[]
  for a,b,s in [(3,40,1),(40,48,1),(48,64,2),(64,64,1),(64,96,2),(96,96,1),(96,96,1)]:
   layers += [nn.Conv2d(a,b,3,s,1),nn.GroupNorm(8,b),nn.SiLU()]
  self.extract=nn.Sequential(*layers)
  self.head=nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Linear(96,12))
 def forward(self,x):
  a=x-x.mean((1,2),keepdim=True)
  h=a[:,None]-F.avg_pool2d(F.pad(a[:,None],(1,1,1,1),mode='reflect'),3,1)
  sd=h.square().mean((2,3),keepdim=True).sqrt().clamp_min(.25)
  z=self.extract(torch.cat([a[:,None]/a.std((1,2),keepdim=True)[:,None].clamp_min(1),h/sd,sd.log().expand_as(h)*.4],1))
  return self.head(torch.cat([z.mean((2,3)),z.std((2,3))],1))
def predict(net,im):
 patches=im.unfold(0,patch,16).unfold(1,patch,16).reshape(-1,patch,patch).float()
 h=patches[:,1:-1,1:-1]-(patches[:,:-2,1:-1]+patches[:,2:,1:-1]+patches[:,1:-1,:-2]+patches[:,1:-1,2:])/4
 good=h.square().mean((1,2)).sqrt()>1.8
 if not good.any():return None
 p=patches[good];pred=[]
 # Undo reflections' swapping of the +/-45 degree directions.
 for x,perm in [(p,[0,1,2,3]),(p.flip((1,)),[0,3,2,1]),(p.transpose(1,2),[2,1,0,3]),(p.transpose(1,2).flip((1,)),[2,3,0,1])]:
  y=torch.cat([net(t) for t in x.split(96)]).reshape(-1,4,3)
  pred.append(y[:,perm])
 return torch.stack(pred).mean(0)

# Predict the sampling family locally, with axial attenuation matched approximately at Nyquist.
from torch import nn
torch.manual_seed(32);rng=np.random.RandomState(32)
def family_kernel(s,t,a,c):
 ang=a[:,None,None]
 s=s[:,None,None];t=t[:,None,None]
 xc=xx*ang.cos()+yy*ang.sin()
 yc=-xx*ang.sin()+yy*ang.cos()
 xc0=xi*ang.cos()+yi*ang.sin();yc0=-xi*ang.sin()+yi*ang.cos()
 pieces=[]
 for fam in range(5):
  q=([0.,2.25,1.49,2.25,2.25][fam])
  # Equalize major/minor attenuation approximately rather than matching their spatial variance.
  sx=(s.square()-q).clamp_min(.10).sqrt();sy=(t.square()-q).clamp_min(.10).sqrt()
  if fam==0:k=torch.exp(-.5*((xc/sx).square()+(yc/sy).square()))
  elif fam<3:
   b=base if fam==1 else box
   g=torch.exp(-.5*((xc0/sx).square()+(yc0/sy).square()))
   k=torch.fft.irfft2(torch.fft.rfft2(b)*torch.fft.rfft2(torch.roll(g,(-11,-11),(-2,-1))),s=(D,D))
  elif fam==3:
   # Three-by-three positive taps applied after bicubic sampling.
   vx=(sx.square()*ang.cos().square()+sy.square()*ang.sin().square())/16
   vy=(sx.square()*ang.sin().square()+sy.square()*ang.cos().square())/16
   cov=(sx.square()-sy.square())*ang.sin()*ang.cos()/16
   ax=(1-(-.5*math.pi**2*vx).exp())/4
   ay=(1-(-.5*math.pi**2*vy).exp())/4
   ad=torch.minimum(torch.minimum(ax,ay),cov.abs()*.37)
   k=(1-2*ax-2*ay+2*ad)*base+(ax-ad)*(base.roll(4,1)+base.roll(-4,1))+(ay-ad)*(base.roll(4,0)+base.roll(-4,0))
   pos=base.roll((4,4),(0,1))+base.roll((-4,-4),(0,1))
   neg=base.roll((4,-4),(0,1))+base.roll((-4,4),(0,1))
   k=k+ad*torch.where(cov>=0,pos,neg)
  else:
   # Integrate over a straight path and convolve with the antialias kernel.
   length=(sy.square()-sx.square()).clamp_min(0).sqrt()*3.10
   g=sum(torch.exp(-.5*((xc0/sx).square()+((yc0-u*length)/sx).square())) for u in torch.linspace(-.5,.5,11,device=dev))
   k=torch.fft.irfft2(torch.fft.rfft2(base)*torch.fft.rfft2(torch.roll(g,(-11,-11),(-2,-1))),s=(D,D))
  pieces.append(k/k.sum((1,2),keepdim=True))
 ks=torch.stack(pieces);return ks[c,torch.arange(len(c),device=dev)]
def pk(b,fixed=None):
 s=torch.rand(b,device=dev)*.9+1.45;t=s+torch.rand(b,device=dev)*.95+.45
 a=torch.rand(b,device=dev)*math.pi;c=torch.randint(5,(b,),device=dev)
 if fixed is not None:s.fill_(1.76);t.fill_(2.69);a.fill_(-.235);c.fill_(fixed)
 return family_kernel(s,t,a,c),c
net=Regress().to(dev);net.head[-1]=nn.Linear(96,5).to(dev);opt=torch.optim.AdamW(net.parameters(),lr=.001)
with torch.enable_grad():
 for i in range(2300):
  k,y=pk(72)
  x=patches(data[:34],len(k),4*(patch-1)+D)
  z=F.conv2d(x[None],k[:,None],stride=4,groups=len(k))[0].round().clamp(0,255)
  pred=net(z);loss=F.cross_entropy(pred,y)
  opt.zero_grad();loss.backward();opt.step()
  for g in opt.param_groups:g['lr']=.0001+.0009*(1+math.cos(math.pi*i/2300))*.5
  if i%600==0:print(i,loss.item(),(pred.argmax(1)==y).float().mean().item(),flush=True)
def judge(im):
 p=im.unfold(0,32,16).unfold(1,32,16).reshape(-1,32,32).float()
 d=p[:,1:-1,1:-1]-(p[:,:-2,1:-1]+p[:,2:,1:-1]+p[:,1:-1,:-2]+p[:,1:-1,2:])/4
 keep=d.square().mean((1,2)).sqrt()>2
 p=p[keep]
 if not len(p):return torch.full((5,),.2,device=dev)
 return torch.stack([torch.cat([net(q).softmax(1) for q in v.split(64)]).mean(0) for v in [p,p.transpose(1,2),p.flip((1,)),p.flip((2,))]]).mean(0)
for j in range(5):
 k,_=pk(1,j);vals=[]
 for im in data[34:40]:
  lr=F.conv2d(im[None,None].float(),k[:,None],stride=4)[0,0].round().clamp(0,255)
  vals.append(judge(lr))
 print('class',j,torch.stack(vals).mean(0).cpu().numpy().round(3),'by scene',torch.stack(vals).cpu().numpy().round(2),flush=True)
print('target',judge(tar).cpu().numpy().round(3))

