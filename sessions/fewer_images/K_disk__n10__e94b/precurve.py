"""Controlled test for level-spacing evidence of a power applied before reduction."""
import torch,torch.nn as nn,torch.nn.functional as F,numpy as np,cv2,resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=200)
rng=np.random.RandomState(722);torch.manual_seed(722)
powers=np.array([1.,1.15,1.30,1.50]);apps=[.8,1.,1.30]
# Code-level features give the estimator access to single-code periodic effects.
v=np.arange(256.)
f=[(255*(np.rint(255*(v/255)**(1/p))/255)**p-v) for p in powers[1:]]
lut=torch.tensor(np.stack(f),device='cuda',dtype=torch.float32)
def bank():
 result=[]
 for i,a in enumerate(R.fit_hr(38)):
  # Resample slightly for half the scenes to decouple simulation from the
  # original 8-bit lattice. All compared classes see identical underlying color.
  scale=.93 if i%2 else 1.
  w=int(a.shape[1]*scale)//8*8;h=int(a.shape[0]*scale)//8*8
  orig=cv2.resize(a.astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC).clip(0,255)/255
  vals=[]
  for app in apps:
   for p in powers:
    hr=np.rint(255*orig**(app/p))/255
    y=degrade((255*hr**p).astype(np.float32))
    vals.append(torch.from_numpy(y).permute(2,0,1).cuda())
  result.append(torch.stack(vals))
 return result
data=bank()
targets=[torch.from_numpy(a).permute(2,0,1).cuda()[None] for a in R.targets()]
def get(arr,ids,bs,j=None):
 patches=[]; labels=[]
 for i in rng.choice(ids,8):
  a=arr[i];c=rng.randint(len(a),size=bs//8) if j is None else np.full(bs//8,j)
  ys=rng.randint(a.shape[-2]-32,size=len(c));xs=rng.randint(a.shape[-1]-32,size=len(c));ch=rng.randint(3,size=len(c))
  patches.extend(a[k,t,y:y+32,x:x+32] for k,t,y,x in zip(c,ch,ys,xs));labels.extend(c)
 z=torch.stack(patches);x=z.float()[:,None];pred=F.avg_pool2d(F.pad(x,(2,2,2,2),'reflect'),5,1)
 feat=torch.cat([x/255,(x-pred).clamp(-5,5)/3,(x-pred).clamp(-30,30)/20,lut[:,z.long()].permute(1,0,2,3)],1)
 return feat,torch.tensor(labels,device='cuda')
layers=[];c=6
for d,stride in [(32,1),(40,1),(48,2),(64,2),(64,1)]:
 layers.extend([nn.Conv2d(c,d,3,padding=1,stride=stride),nn.BatchNorm2d(d),nn.SiLU()]);c=d
net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(c,len(powers))).cuda()
opt=torch.optim.AdamW(net.parameters(),lr=.0015)
for it in range(3500):
 x,y=get(data,range(28),128)
 with torch.enable_grad():loss=F.cross_entropy(net(x),y%4)
 opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 if it in (1799,2899):opt.param_groups[0]['lr']*=.4
net.eval()
def avg(arr,i,j):
 pp=[]
 for _ in range(8):
  x,_=get(arr,[i],128,j);pp.append(net(x).softmax(1).mean(0))
 return torch.stack(pp).mean(0).cpu().numpy()
for j in range(4):
 # Compare on scenes of all three brightness levels.
 m=np.array([[avg(data,i,j+off) for i in range(28,38)] for off in (0,4,8)])
 print('pre power',powers[j],'class means by brightness',m.mean(1),'between-scene SD',m.std(1).mean(0))
t=np.array([avg(targets,i,0) for i in range(10)]);print('target',t.mean(0),t.std(0),'individual',t)

