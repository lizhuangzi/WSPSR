import numpy as np, torch, math, resolve as R, torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=170)
def fit(a):
 x=R.to_t(a)[None]*255
 lum=x.mean(1,keepdim=True)
 m=(lum==F.max_pool2d(lum,7,1,3))&(lum>80)
 ids=m[0,0,4:-4,4:-4].nonzero()
 z=F.unfold(x,9).reshape(3,81,-1)[:,:,ids[:,0]*(x.shape[-1]-8)+ids[:,1]].permute(2,0,1)
 H,W=x.shape[-2:]
 center=z[:,:,40]
 u=torch.arange(-4,5,device='cuda');yy,xx=torch.meshgrid(u,u,indexing='ij');xx=xx.flatten().float();yy=yy.flatten().float()
 outer=(xx.square()+yy.square())>11
 bg=z[:,:,outer].median(2).values
 contrast=(center-bg)
 p=torch.zeros(len(z),3,10,device='cuda');p[:,:,5]=bg/100;p[:,:,6]=contrast/100
 with torch.enable_grad():
  p.requires_grad_();opt=torch.optim.Adam([p],lr=.035)
  for i in range(200):
   dx=(xx-p[:,:,0:1])/p[:,:,2:3].exp()
   dy=(yy-p[:,:,1:2])/p[:,:,3:4].exp()
   rho=p[:,:,4:5].tanh()*.9
   g=torch.exp(-.5*(dx.square()-2*rho*dx*dy+dy.square())/(1-rho.square()))
   approx=p[:,:,5:6]+p[:,:,6:7]*g+.1*(xx*p[:,:,7:8]+yy*p[:,:,8:9])
   res=(approx*100-z)
   w=torch.exp(-(xx.square()+yy.square())/10)
   loss=(w*(res/contrast.clamp_min(18)[:,:,None]).square()).mean(2).sum()
   opt.zero_grad();loss.backward();opt.step()
 err=(w*(res/contrast.clamp_min(18)[:,:,None]).square()).mean(2).sqrt()
 sig=p[:,:,2:4].exp();cov=p[:,:,4].tanh()*.9*sig.prod(2)
 v=sig.square()
 for j in range(3):
  ok=(contrast[:,j]>35)&(err[:,j]<.075)&(center[:,j]<250)&(p[:,j,:2].abs().amax(1)<1.3)
  met=torch.stack([sig[:,j,0],sig[:,j,1],v[:,j,1]-v[:,j,0],cov[:,j]],1)
  print('spots',j,int(ok.sum()),'q',torch.quantile(met[ok],torch.tensor([.05,.15,.5,.85,.95],device='cuda'),dim=0).cpu().numpy() if ok.any() else None)
  sharp=ok & (v[:,j].sum(1)<2.)
  print('sharp group',int(sharp.sum()),met[sharp].median(0).values.tolist() if sharp.any() else None)
  if j!=1:
   ok &= (contrast[:,1]>35)&(err[:,1]<.075)&(center[:,1]<250)
   shift=p[:,j,:2]-p[:,1,:2]
   print('xy shift and variance difference',torch.quantile(torch.cat([shift,v[:,j]-v[:,1]],1)[ok],torch.tensor([.1,.5,.9],device='cuda'),dim=0).cpu().numpy() if ok.any() else None)
   for zmask in [(ids[:,1]<W*.3),(ids[:,1]>W*.7),((ids[:,1]>W*.3)&(ids[:,1]<W*.7))]:
    if (ok&zmask).any():print('region median shift',int((ok&zmask).sum()),shift[ok&zmask].median(0).values.tolist())
fit(R.targets()[0])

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
net=Regress().to(dev);opt=torch.optim.AdamW(net.parameters(),lr=.001)
with torch.enable_grad():
 for step in range(1800):
  x,y=make(data[:34],draw(64))
  pred=net(x)
  loss=F.smooth_l1_loss(pred,y,beta=.15)
  for g in opt.param_groups:g['lr']=.00008+.00092*(1+math.cos(math.pi*step/1800))*.5
  opt.zero_grad();loss.backward();opt.step()
  if step%300==0:print(step,float(loss),flush=True)
print('layout rows along x, positive diagonal, y, negative diagonal; columns .20 .35 .49 cycles/LR; units -ln amplitude')
for sx,sy,angle,kind in [(1.65,2.65,-16,0),(.05,.05,0,1),(1.0,2.2,-16,1),(1.1,2.,0,0)]:
 param=torch.tensor([[sx,sy,math.radians(angle),kind]],device=dev)
 k=kernels(param);eds=[]
 for h in data[34:40]:
  im=F.conv2d(h[None,None].float(),k[:,None],stride=4)[0,0].round().clamp(0,255)
  pred=predict(net,im)
  if pred is not None:eds.append(pred.median(0).values)
 print('truth',sx,sy,kind,response(k).reshape(4,3).cpu().numpy().round(2),'inferred',torch.stack(eds).median(0).values.cpu().numpy().round(2),'Q range',torch.quantile(torch.stack(eds),torch.tensor([.15,.85],device=dev),dim=0).cpu().numpy().round(2),flush=True)
pred=predict(net,tar);print('target Q25,50,75',len(pred),torch.quantile(pred,torch.tensor([.25,.5,.75],device=dev),dim=0).cpu().numpy().round(2),flush=True)

