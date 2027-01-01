import numpy as np, torch, cv2, torch.nn as nn, torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=3,linewidth=160,suppress=True)
torch.manual_seed(305);rng=np.random.RandomState(305)
torch.set_grad_enabled(True)
yy,xx=np.mgrid[-7:9,-7:9]-.5;t=np.deg2rad(22)
k=np.exp(-.5*(((xx*np.cos(t)+yy*np.sin(t))/2.02)**2+((yy*np.cos(t)-xx*np.sin(t))/1.35)**2))
def down(h):
 return torch.from_numpy(cv2.filter2D(h.astype(np.float32),-1,k/k.sum())[2::4,2::4].copy()).cuda().permute(2,0,1)/255.
images=[down(h) for h in R.fit_hr(38)]
real=[R.to_t(im) for im in R.targets()]
def batch(ims,n):
 parts=[]
 for _ in range(n):
  im=ims[rng.randint(len(ims))]
  y=rng.randint(im.shape[1]-32+1); x=rng.randint(im.shape[2]-32+1)
  p=im[:,y:y+32,x:x+32]
  if rng.rand()<.5:p=p.transpose(1,2)
  if rng.rand()<.5:p=p.flip([-1])
  parts.append(p)
 return torch.stack(parts)
class Predictor(nn.Module):
 def __init__(self):
  super().__init__()
  layers=[]
  for a,b,s in [(12,48,1),(48,48,2),(48,64,1),(64,64,2),(64,96,1),(96,96,2)]:
   layers.extend([nn.Conv2d(a,b,3,s,1),nn.GroupNorm(8,b),nn.SiLU()])
  self.features=nn.Sequential(*layers);self.lin=nn.Linear(96,1)
 def forward(self,x):
  pad=lambda v:F.pad(v,(1,1,1,1),mode='reflect')
  sm=F.avg_pool2d(pad(x),3,1)
  hi=x-sm
  def norm(v): return v/(v.square().mean((-1,-2),keepdim=True)+.00001).sqrt()
  xx=torch.cat([x*2-1,norm(hi),norm(x-x.mean((-1,-2),keepdim=True)),(hi*50).asinh()],1)
  return self.lin(self.features(xx).mean((-2,-1)))[:,0]
net=Predictor().cuda().to(memory_format=torch.channels_last)
opt=torch.optim.AdamW(net.parameters(),lr=.0007)
def test():
 with torch.no_grad():
  for gamma in [1.,1.22,1.45,'target']:
   preds=[]
   for im in (real if gamma=='target' else images[28:]):
    p=batch([im],160)
    if gamma!='target':p=(p.clamp(0,1).pow(gamma)*255).round()/255
    with torch.autocast('cuda',dtype=torch.float16): v=net(p).float()
    preds.append(v.median().item())
   print(gamma,'log gamma pred',np.round(preds,3),'avg',np.mean(preds),flush=True)
for i in range(2400):
 p=batch(images[:28],80)
 # Change scene exposure independent of response, then simulate response+rounding.
 logg=torch.empty((len(p),1,1,1),device='cuda').uniform_(-.5,.56)
 scale=torch.empty_like(logg).uniform_(-.45,.45).exp()
 color=torch.empty((len(p),3,1,1),device='cuda').uniform_(-.12,.12).exp()
 p=((p*scale*color).clamp(0,1)+.000001).pow(logg.exp())
 noise=torch.randn_like(p)*torch.rand_like(logg)*.003
 p=((p+noise).clamp(0,1)*255).round()/255
 with torch.autocast('cuda',dtype=torch.bfloat16):
  pred=net(p)
 loss=F.smooth_l1_loss(pred.float(),logg.flatten(),beta=.15)
 opt.zero_grad();loss.backward();opt.step()
 if i==1199: opt.param_groups[0]['lr']=.00025
 if i in [799,2399]: print('iteration',i);test()


