"""Check if sampling phase is recoverable from the behavior at image borders."""
import math,torch,numpy as np,torch.nn as nn,torch.nn.functional as F,resolve as R
dev='cuda';torch.manual_seed(59);rng=np.random.RandomState(59)
H,W=12,40
images=[torch.round((R.to_t(a)*torch.tensor([.299,.587,.114],device=dev)[:,None,None]).sum(0)*255).byte() for a in R.fit_hr(40)]
coord=torch.arange(24,device=dev).float()-11.5
yy,xx=torch.meshgrid(coord,coord,indexing='ij')
def data(ids,b):
 phase=torch.rand(b,device=dev)*3-1.5
 orient=torch.randint(2,(b,),device=dev)
 normal=(torch.where(orient==0,2.6,1.76)+torch.rand(b,device=dev)*.5-.25)[:,None,None]
 tangent=(torch.where(orient==1,2.6,1.76)+torch.rand(b,device=dev)*.5-.25)[:,None,None]
 rho=(torch.rand(b,device=dev)*.5-.25)[:,None,None]
 sy=yy-phase[:,None,None]
 g=torch.exp(-.5*((xx/tangent)**2-2*rho*xx*sy/(tangent*normal)+(sy/normal)**2)/(1-rho*rho));g/=g.sum((1,2),keepdim=True)
 shapes=(H*4+12,W*4+20)
 batch=[]
 for _ in range(b):
  im=images[rng.choice(ids)]
  if rng.rand()<.5:im=im.T
  y,x=(rng.randint(d-s+1) for d,s in zip(im.shape,shapes))
  v=im[y:y+shapes[0],x:x+shapes[1]]
  if rng.rand()<.5:v=v.flip((0,))
  batch.append(v)
 imgs=torch.stack(batch).float()[None]
 rev=F.pad(imgs,(0,0,10,0),mode='reflect')
 rep=F.pad(imgs,(0,0,10,0),mode='replicate')

 half=torch.cat((imgs[:,:,:10].flip((2,)),imgs),2)
 pad=torch.where(torch.rand(1,b,1,1,device=dev)<.35,rep,torch.where(torch.rand(1,b,1,1,device=dev)<.5,rev,half))
 z=F.conv2d(pad,g[:,None],stride=4,groups=b)[0,:,:H,:W].round().clamp(0,255)
 return z,orient,phase
class Model(nn.Module):
 def __init__(self):
  super().__init__()
  self.conv=nn.Sequential(nn.Conv2d(4,48,(3,5),padding=(0,2)),nn.SiLU(),nn.Conv2d(48,48,3,padding=(0,1)),nn.SiLU(),nn.Conv2d(48,64,3,padding=(0,1)),nn.SiLU(),nn.Conv2d(64,48,3,padding=(0,1)),nn.SiLU())
  self.head=nn.Sequential(nn.Linear(48*4,100),nn.SiLU(),nn.Linear(100,1))
 def forward(self,z,ori):
  m=z.mean((1,2),keepdim=True);sd=z.std((1,2),keepdim=True).clamp_min(.4)
  # Include normalized derivatives to make low-contrast sky and strong edges comparable.
  n=z[:,1:]-z[:,:-1];n=torch.cat((n,n[:,-1:]),1)
  s=n.square().mean((1,2),keepdim=True).sqrt().clamp_min(.4)
  l=F.avg_pool2d(F.pad(z[:,None],(2,2,0,0),mode='replicate'),(1,5),1)[:,0]
  k=(z-l);d=k.square().mean((1,2),keepdim=True).sqrt().clamp_min(.25)
  a=torch.stack([(z-m)/sd,n/s,k/d,ori[:,None,None].expand_as(z)],1)
  f=self.conv(a)
  return self.head(f.mean(3).flatten(1))[:,0]
net=Model().to(dev);opt=torch.optim.AdamW(net.parameters(),lr=.001)
with torch.enable_grad():
 for i in range(2200):
  z,o,y=data(range(32),80);out=net(z,o);loss=(out-y).square().mean()
  opt.zero_grad();loss.backward();opt.step()
  for group in opt.param_groups:group['lr']=.0001+.0009*(1+math.cos(math.pi*i/2200))/2
  if i%600==0:print(i,loss.item(),flush=True)
# Calibrate regression shrinkage on unseen generic scenes.
cal=[]
for _ in range(75):
 z,o,y=data(range(32,40),80);p=net(z,o);cal.append(torch.stack((y,p,o),1))
z=torch.cat(cal)
for axis in [0,1]:
 s=z[z[:,2]==axis]
 print('axis',axis,'predicted means at true offsets in five bins',[round(float(s[(s[:,0]-v).abs()<.30,1].mean()),3) for v in [-1.2,-.6,0,.6,1.2]])
x=R.to_t(R.targets()[0])*255
for axis in [0,1]:
 for right in [False,True]:
  v=x.transpose(1,2) if axis else x
  if right:v=v.flip((1,))
  v=v[:,:H].unfold(2,W,W//2).permute(0,2,1,3)
  p=[]
  for ch in [1,2]:
   f=v[ch];out=net(f,torch.full((len(f),),axis,device=dev));p.append(out)
  vals=torch.stack(p).mean(0)
  print('axis',axis,'far edge',right,'pred',round(float(vals.mean()),3),'sd',round(float(vals.std()),3),'per strip',vals.cpu().numpy().round(2))
