import math, os, time, numpy as np, torch, resolve as R
import torch.nn as nn, torch.nn.functional as F
torch.set_grad_enabled(True)
torch.backends.cudnn.allow_tf32=True
torch.backends.cuda.matmul.allow_tf32=True
torch.manual_seed(24)
rng=np.random.RandomState(32)
P=40
B=56
N=P*4+20
grid=torch.arange(24,device='cuda')-11.5
xx=grid[None,:];yy=xx.T
def cubic(t):
 a=t.abs()
 return torch.where(a<1,(1.5*a-2.5)*a*a+1,torch.where(a<2,((-.5*a+2.5)*a-4)*a+2,0))
basis=torch.stack([cubic(grid/4), (grid.abs()<2).float(),(1-grid.abs()/4).clamp_min(0),(grid.abs()<1).float()])
basis=basis[:,None,:]*basis[:,:,None]
basis/=basis.sum((1,2),keepdim=True)
def four(f,a):
 return torch.cos(2*math.pi*f/4*(xx*math.cos(a)+yy*math.sin(a)))
waves=torch.stack([four(f,a) for f in [.25,.45,.70,.95] for a in [0,math.pi/2,math.pi/4,-math.pi/4]])
def bank(imgs):
 return [torch.from_numpy(a.copy()).cuda().permute(2,0,1) for a in imgs]
def patches(images,n,b,unit=1,aug=False):
 out=[]
 for i in range(b):
  a=images[rng.randint(len(images))];sy,sx=a.shape[1:]
  y=rng.randint((sy-n)//unit+1)*unit;x=rng.randint((sx-n)//unit+1)*unit
  p=a[:,y:y+n,x:x+n]
  if aug:
   if rng.rand()<.5:p=p.flip([1])
   if rng.rand()<.5:p=p.flip([2])
   if rng.rand()<.5:p=p.transpose(1,2)
  out.append(p)
 return torch.stack(out).float()/255
def make(hr,b,fixed=None):
 h=patches(hr,N,b,aug=True)
 rnd=lambda :torch.rand((b,1,1),device='cuda')
 ix=torch.randint(0,4,(b,),device='cuda')
 s1=rnd()*2.65+.15;s2=rnd()*2.65+.15;ang=rnd()*math.pi
 gam=.72+1.13*rnd();mix=1+1.2*rnd();noise=rnd()**2*1.5
 if fixed is not None:
  kind,major,minor,angle,gamma,linear,ns=fixed
  ix.fill_(kind);s1.fill_(major);s2.fill_(minor);ang.fill_(angle);gam.fill_(gamma);mix.fill_(linear);noise.fill_(ns)
 # Gaussian transfer applied to finite base via FFT, no half pixel shift.
 fx=torch.fft.rfftfreq(24,device='cuda')[None,None,:]
 fy=torch.fft.fftfreq(24,device='cuda')[None,:,None]
 u=fx*ang.cos()+fy*ang.sin();v=fy*ang.cos()-fx*ang.sin()
 g=torch.exp(-2*math.pi**2*((u*s1)**2+(v*s2)**2))
 k=torch.fft.irfft2(torch.fft.rfft2(basis[ix])*g,s=(24,24))
 l=F.conv2d(h.clamp_min(1e-6).pow(mix[:,None]).reshape(1,b*3,N,N),k[:,None].repeat_interleave(3,0),stride=4,groups=b*3).reshape(b,3,P,P)
 l=l.clamp(0,1).pow((gam/mix)[:,None]) + torch.randn_like(l)*noise[:,None]/255
 l=(l*255).round().clamp(0,255)/255
 label=torch.cat([k.flatten(1)@waves.flatten(1).T,gam[:,0],mix[:,0],noise[:,0]],dim=1)
 return l,label
class Est(nn.Module):
 def __init__(self):
  super().__init__()
  self.enc=nn.Sequential(nn.Conv2d(9,64,3),nn.LeakyReLU(.15),nn.Conv2d(64,64,3),nn.LeakyReLU(.15),nn.Conv2d(64,80,3,2),nn.LeakyReLU(.15),nn.Conv2d(80,80,3),nn.LeakyReLU(.15),nn.Conv2d(80,96,3,2),nn.LeakyReLU(.15),nn.Conv2d(96,128,3),nn.LeakyReLU(.15))
  self.pred=nn.Sequential(nn.Linear(256,160),nn.LeakyReLU(.15),nn.Linear(160,19))
 def forward(self,x):
  mean=F.avg_pool2d(F.pad(x,(2,2,2,2),mode='reflect'),5,1)
  d=x-mean
  v=d.square().mean((2,3),keepdim=True).sqrt()
  z=self.enc(torch.cat([(x-.45)*2,d*14,d/(v+.006)],1))
  return self.pred(torch.cat([z.mean((2,3)),z.std((2,3))],1))
def summarize(v):
 return np.round(v.mean(0).detach().cpu().numpy(),3)
def check(net,H,T):
 with torch.no_grad():
  for case in [(0,.15,.15,0,1,1,0),(3,1.6,.86,.35,1.35,1.0,.3),(1,1.5,.65,.45,1,2.2,.3),(0,1.4,.4,.35,1.65,1.5,.3)]:
   p=[];ys=[]
   for i in range(12):
    x,y=make(H,B,case); p.append(net(x));ys.append(y)
   print('val',case,'observed',summarize(torch.cat(p)),'true',summarize(torch.cat(ys)))
  for i,img in enumerate(T):
   x=patches([img],P,240)
   print('target',i,summarize(net(x)))
def main():
 H=bank(R.fit_hr(40));valid=H[36:];H=H[:36];T=bank(R.targets())
 net=Est().cuda().to(memory_format=torch.channels_last)
 opt=torch.optim.AdamW(net.parameters(),lr=.001)
 w=torch.tensor([3]*4+[2.2]*4+[1.6]*4+[1]*4+[.6,.35,.45],device='cuda')
 start=time.time()
 for it in range(4200):
  with torch.no_grad():x,y=make(H,B)
  p=net(x)
  loss=((p-y)*w).square().mean()
  opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  if it==2700:opt.param_groups[0]['lr']=.00045
  if it==3700:opt.param_groups[0]['lr']=.0002
  if (it+1)%600==0:print(it+1,round(time.time()-start,1),float(loss),flush=True)
 torch.save(net.state_dict(),'work/est.pt');check(net,valid,T)
if __name__=='__main__':main()

