"""Factorial tone experiment: vary scene appearance and the mixing law independently."""
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F,resolve as R
from degrade import degrade
rng=np.random.RandomState(154);torch.manual_seed(154)
ns={};src=open('work/degrade.py').read().replace('return filtered[:,0].round().clamp_(0,255).byte().permute(1,2,0).contiguous().cpu().numpy()', 'return filtered[:,0].permute(1,2,0).contiguous().cpu().numpy()');exec(src,ns); D=ns['degrade']
powers=[.68,1,1.35,1.8]
appear=[.8,1.,1.30]
imgs=[]
for h in R.fit_hr(38):
 h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
 hr=(h.astype(np.float32)/255)
 arr=[]
 for g in appear:
  for p in powers:
   d=D(255*hr**(g/p)).clip(0,255)
   rgb=np.rint(255*(d/255)**p).astype('uint8')
   arr.append(torch.from_numpy(rgb).permute(2,0,1).cuda())
 imgs.append(torch.stack(arr))
targets=[torch.from_numpy(a).permute(2,0,1).cuda()[None] for a in R.targets()]
def crop(data,ids,bs, fixed=None):
 x=[];yy=[]
 for i in rng.choice(ids,8):
  a=data[i];idx=rng.randint(len(a),size=bs//8) if fixed is None else np.full(bs//8,fixed)
  sy=rng.randint(a.shape[2]-32,size=len(idx));sx=rng.randint(a.shape[3]-32,size=len(idx))
  x.extend(a[j,:,y:y+32,z:z+32] for j,y,z in zip(idx,sy,sx));yy.extend(idx)
 v=torch.stack(x).float()/255
 h=v-F.avg_pool2d(F.pad(v,(2,2,2,2),'reflect'),5,1)
 h=(h/(h.square().mean((2,3),keepdim=True)+.000015).sqrt()).clamp(-8,8)
 return torch.cat([v,h],1),torch.tensor(yy,device='cuda')
class Net(nn.Module):
 def __init__(self):
  super().__init__();lst=[];c=6
  for d,s in [(48,1),(48,1),(64,2),(64,1),(96,2),(96,1),(96,2)]:
   lst.extend([nn.Conv2d(c,d,3,stride=s,padding=1),nn.BatchNorm2d(d),nn.SiLU()]);c=d
  self.body=nn.Sequential(*lst);self.out=nn.Linear(c,7)
 def forward(self,x):return self.out(self.body(x).mean((2,3)))
net=Net().cuda().to(memory_format=torch.channels_last);opt=torch.optim.AdamW(net.parameters(),lr=.001)
for it in range(5200):
 x,y=crop(imgs,range(28),96)
 if rng.rand()<.5:x=x.flip([3])
 if rng.rand()<.5:x=x.transpose(2,3)
 with torch.enable_grad():
  v=net(x)
  loss=F.cross_entropy(v[:,:4],y%4)+.15*F.cross_entropy(v[:,4:],y//4)
 opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 if it in (2599,3999):opt.param_groups[0]['lr']*=.4
net.eval()
def score(data,i,j):
 obs=[]
 for _ in range(6):
  x,_=crop(data,[i],128,j);z=net(x)
  obs.append(torch.cat([z[:,:4].softmax(1),z[:,4:].softmax(1)],1).mean(0))
 return torch.stack(obs).mean(0).cpu().numpy()
ref=np.array([[score(imgs,i,j) for i in range(28,38)] for j in range(12)])
t=np.array([score(targets,i,0) for i in range(10)])
# Use the two expected powers, then compare with per-scene scatter on unseen HR.
def ev(x):return np.stack([(x[:,:,:4]*powers).sum(2),(x[:,:,4:]*appear).sum(2)],2)
s=ev(ref);v=ev(t[None])[0]
for j,a in enumerate(s):
 print('control appearance, mixing',appear[j//4],powers[j%4], 'mean and scene SD',np.round(a.mean(0),3),np.round(a.std(0),3))
print('real mean/SD',np.round(v.mean(0),3),np.round(v.std(0),3),'per image',np.round(v,3))

