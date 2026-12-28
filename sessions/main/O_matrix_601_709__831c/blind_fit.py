"""Calibrated blind blur estimator. Train on the first 28 generic scenes, calibrate on the next ten."""
import torch
import numpy as np
import torch.nn.functional as F
from torch import nn
import resolve as R
from degrade import degrade
torch.manual_seed(812); rng=np.random.default_rng(812)
D='cuda'; P=48; BATCH=48
def y8(img):
 x=R.to_t(img)
 return ((.299*x[0]+.587*x[1]+.114*x[2])*255).round().byte()
def crops(bank,k,n,aug=False):
 out=[]
 for _ in range(k):
  a=bank[rng.integers(len(bank))]
  i,j=rng.integers(a.shape[0]-n+1),rng.integers(a.shape[1]-n+1)
  z=a[i:i+n,j:j+n]
  if aug:
   if rng.integers(2):z=z.T
   if rng.integers(2):z=z.flip((0,))
   if rng.integers(2):z=z.flip((1,))
  out.append(z)
 return torch.stack(out)[:,None].float()
q=torch.arange(-9,10,device=D);y,x=torch.meshgrid(q,q,indexing='ij');box=torch.ones(1,1,4,4,device=D)/16
def apply_patch(hr,param):
 ma,mi,ang=param[:,0,None,None],param[:,1,None,None],param[:,2,None,None]*np.pi/180
 a=x*ang.cos()+y*ang.sin();b=-x*ang.sin()+y*ang.cos()
 g=torch.exp(-.5*((a/ma).square()+(b/mi).square()))
 g=F.conv2d(g[:,None],box,padding=3)
 g=g/g.sum((1,2,3),keepdim=True)
 return F.conv2d(hr.transpose(0,1),g,stride=4,groups=len(g)).transpose(0,1)
class Estimator(nn.Module):
 def __init__(self):
  super().__init__()
  ch=[3,32,48,64,96,96]
  layers=[]
  for i in range(len(ch)-1):
   layers += [nn.Conv2d(ch[i],ch[i+1],3,stride=2 if i in (1,3) else 1,padding=1),nn.GroupNorm(8,ch[i+1]),nn.SiLU()]
  self.features=nn.Sequential(*layers);self.out=nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Linear(96,3))
 def forward(self,x):
  # Reject patch-level contrast and exposure. Retain local derivative statistics.
  x=x/255;g=x-F.avg_pool2d(F.pad(x,(1,1,1,1),mode='reflect'),3,1)
  lo=x-F.avg_pool2d(F.pad(x,(3,3,3,3),mode='reflect'),7,1)
  norm=lambda t:t/(t.square().mean((2,3),keepdim=True)+.000004).sqrt()
  z=self.features(torch.cat((norm(x-x.mean((2,3),keepdim=True)),norm(g),norm(lo)),1))
  return self.out(torch.cat((z.mean((2,3)),z.square().mean((2,3)).sqrt()),1))
hrs=R.fit_hr(38);bank=[y8(h) for h in hrs[:28]];est=Estimator().cuda()
cen=torch.tensor([2.4,1.,77.],device=D);scale=torch.tensor([.53,.48,18.],device=D)
opt=torch.optim.AdamW(est.parameters(),lr=.001)
for it in range(2000):
 val=(torch.rand(BATCH,3,device=D)*2-1)*1.65
 img=crops(bank,BATCH,4*P+18,True)
 p=cen+val*scale
 lr=apply_patch(img,p)
 # Approximate the luma quantization of rounded RGB rather than quantizing luma a second time.
 lr=lr+(torch.rand_like(lr)-.5)*.75
 with torch.enable_grad():
  loss=F.smooth_l1_loss(est(lr),val)
 opt.zero_grad();loss.backward();opt.step()
 if it==1400:opt.param_groups[0]['lr']=.00035
 if (it+1)%500==0:print('blur regressor',it+1,loss.item(),flush=True)
def estimates(imgs):
 rows=[]
 for img in imgs:
  x=R.to_t(img);x=(.299*x[0]+.587*x[1]+.114*x[2])*255
  z=x.unfold(0,P,32).unfold(1,P,32).reshape(-1,1,P,P)
  keep=(z.amax((1,2,3))-z.amin((1,2,3)))>32
  v=torch.cat([est(c) for c in z[keep].split(96)])
  rows.append((v.median(0).values*scale+cen).cpu().numpy())
 return np.array(rows)
t=estimates(R.targets());print('target by image',np.round(t,2),flush=True)
from pathlib import Path
code=Path(__file__).with_name('degrade.py').read_text()
vs=[];ys=[]
for ma,mi,angle in [(2.4,1.,77.),(2.7,1.,77.),(2.1,1.,77.),(2.4,1.3,77.),(2.4,.7,77.),(2.4,1.,87.),(2.4,1.,67.)]:
 ns={};exec(code.replace('major / 2.4','major / '+str(ma)).replace('minor / 1.10','minor / '+str(mi)).replace('deg2rad(77.5)','deg2rad('+str(angle)+')'),ns)
 ims=[ns['degrade'](h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in hrs[28:]]
 v=estimates(ims);vs.append(v.mean(0));ys.append([ma,mi,angle])
 print('heldout',ys[-1],v.mean(0), 'std',v.std(0),flush=True)
cal=np.linalg.lstsq(np.c_[vs,np.ones(len(vs))],ys,rcond=None)[0]
print('calibrated target',np.r_[t.mean(0),1]@cal,flush=True)



