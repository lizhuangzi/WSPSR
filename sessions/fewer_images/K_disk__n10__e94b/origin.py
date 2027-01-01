import torch,torch.nn as nn,torch.nn.functional as F,numpy as np,resolve as R
rng=np.random.RandomState(903)
torch.manual_seed(903)
hr=[(R.to_t(a)*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)*255 for a in R.fit_hr(38)]
targets=[(R.to_t(a)*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)*255 for a in R.targets()]
# Each strip is oriented with the exterior at the top. Train on fresh interior cuts
# so that the comparison depends on boundary formation, not sky, ground or scene.
z=torch.arange(-6,10,device='cuda').float()
D=[0,.5,1.,1.5,2.,2.5,3.]
ks=[]
for d in D:
 r=torch.hypot(z[:,None]-d,z[None,:]-1.5)
 k=(3.9-r).clamp(0,1);ks.append(k/k.sum())
K=torch.stack(ks)[:,None]
W=40*4;H=12*4
def synth(bs,ids=range(32),method=None,didx=None):
 xs=[];labs=[]
 for _ in range(bs):
  a=hr[rng.choice(ids)];y=rng.randint(a.shape[0]-H);x=rng.randint(a.shape[1]-W)
  if rng.rand()<.5:a=a[y:y+H,x:x+W].flip([0])
  else:a=a[y:y+H,x:x+W]
  xs.append(a)
  labs.append(rng.randint(7) if didx is None else didx)
 x=torch.stack(xs)[:,None]
 mode=rng.choice(['reflect','replicate','symmetric']) if method is None else method
 if mode=='symmetric':
  x=torch.cat([x[:,:,:6].flip([2]),x,x[:,:,-6:].flip([2])],2)
  x=F.pad(x,(6,6,0,0),'reflect')
 else:x=F.pad(x,(6,6,6,6),mode)
 l=torch.tensor(labs,device='cuda')
 y=F.conv2d(x,K,stride=4)[torch.arange(bs,device='cuda'),l]
 y=(y+torch.rand_like(y)*.6-.3)[:,:,:]
 return y,l
def prep(z):
 z=z[:,:,2:-2]
 v=z[:,1:]-z[:,:-1]
 scale=v[:,2:7].square().mean((1,2)).add(1).sqrt()[:,None,None]
 return torch.stack([(z-z.mean((1,2),keepdim=True))/(z.std((1,2),keepdim=True)+1),
  F.pad(v/scale,(0,0,0,1)), F.pad((z[:,:,1:]-z[:,:,:-1])/scale,(0,1))],1).clamp(-6,6)
net=nn.Sequential(nn.Conv2d(3,48,3,padding=1),nn.BatchNorm2d(48),nn.SiLU(),nn.Conv2d(48,64,3,padding=1),nn.BatchNorm2d(64),nn.SiLU(),nn.Conv2d(64,64,3,stride=(1,2),padding=1),nn.BatchNorm2d(64),nn.SiLU(),nn.Conv2d(64,32,3,padding=1),nn.SiLU(),nn.AdaptiveAvgPool2d((4,1)),nn.Flatten(),nn.Linear(128,7)).cuda()
opt=torch.optim.AdamW(net.parameters(),lr=.001)
for it in range(2800):
 x,l=synth(80)
 with torch.enable_grad(): loss=F.cross_entropy(net(prep(x)),l)
 opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 if it==1800:opt.param_groups[0]['lr']=.0004
net.eval(); ds=torch.tensor(D,device='cuda')
def score(x):return (net(prep(x)).softmax(1)@ds).mean().item()
for mode in ('reflect','replicate','symmetric'):
 print('control',mode, [round(np.mean([score(synth(80,range(32,38),mode,j)[0]) for _ in range(8)]),3) for j in range(7)])
def obs(a):
 vals=[]
 for g in (a,a.flip([0]),a.T,a.T.flip([0])):
  b=g[:12].unfold(1,40,8).permute(1,0,2)
  vals.append(score(b))
 return vals
print('reference risk: left/top vs right/bottom under wild boundaries')
v=np.array([obs(t) for t in targets]);print('individual real',v.round(3),'mean',v.mean(0),'median',np.median(v,0),'mean diff',(v[:,[0,2]]-v[:,[1,3]]).mean(0))

