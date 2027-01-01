import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, resolve as R, time
torch.manual_seed(125);torch.backends.cudnn.allow_tf32=True
rng=np.random.RandomState(125)
H=[x[:x.shape[0]//8*8,:x.shape[1]//8*8] for x in R.fit_hr(38)]
T=R.targets()
n=24
ss=np.arange(n)-(n-1)/2;u,v=np.meshgrid(ss,ss);r=(u*u+v*v)**.5
t=abs(ss/4);bc=(1.5*t**3-2.5*t**2+1)*(t<=1)+(-.5*t**3+2.5*t**2-4*t+2)*((t>1)&(t<=2))
outer=lambda k:k[:,None]*k[None,:]
kernels={}
def put(name,k):
 kernels[name]=k/k.sum()
put('bicubic',outer(bc))
for s in (.9,1.35,1.7):
 g=np.exp(-.5*(np.arange(-6,7)/s)**2); put('bic+g'+str(s),outer(np.convolve(bc,g,'same')))
for s in (1.6,1.9,2.15):
 put('Gauss'+str(s),np.exp(-.5*(r/s)**2))
for s in (3.0,3.25,3.5):
 put('disk'+str(s),np.clip(s+.5-r,0,1))
put('triangle',outer(np.maximum(0,1-t)))
box=outer((abs(ss)<2).astype(float));point=outer((abs(ss)==.5).astype(float))
for s in (.45,.6,.75):
 for nm,k in [('box',box),('bic',outer(bc)),('point',point)]:
  # separable three-tap LR Gaussian applied after first filter
  g=np.exp(-.5*(np.arange(-2,3)/s)**2);g=g/g.sum()
  sm=sum(np.roll(k,4*i,0)*a for i,a in zip(range(-2,3),g))
  sm=sum(np.roll(sm,4*i,1)*a for i,a in zip(range(-2,3),g))
  put(nm+'LR'+str(s),sm)
# more rounded optics: soft disk convolved with smaller Gaussian
for s in (1.0,1.4):
 k=np.clip(3.0+.5-r,0,1)
 g=np.exp(-.5*(np.arange(-4,5)/s)**2);g=g/g.sum()
 for ax in (0,1):k=sum(np.roll(k,i,ax)*a for i,a in zip(range(-4,5),g))
 put('disk3+g'+str(s),k)
names=list(kernels); nc=len(names)
def sample_grids():
 K=torch.tensor(np.array(list(kernels.values())),device='cuda',dtype=torch.float32)[:,None]
 imgs=[]
 for j,h in enumerate(H):
  # single-channel luminance, image-wise caching with no per-patch degradation boundary
  x=R.to_t(h); y=(x*x.new_tensor([.299,.587,.114])[:,None,None]).sum(0)[None,None]*255
  yi=F.conv2d(F.pad(y,(10,10,10,10),'reflect'),K,stride=4).clamp(0,255)
  imgs.append(yi[0].to(torch.float16))
 return imgs
images=sample_grids()
target=[(R.to_t(a)*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)[None]*255 for a in T]
def patches(imgs,ids,bs=64,train=False,allc=True):
 X=[];Y=[];P=40
 for i in rng.choice(ids,8,replace=True):
  a=imgs[i]; c=rng.randint(a.shape[0],size=bs//8)
  rows=rng.randint(0,a.shape[-2]-P+1,size=len(c)); cols=rng.randint(0,a.shape[-1]-P+1,size=len(c))
  X.extend(a[j,y:y+P,x:x+P] for j,y,x in zip(c,rows,cols));Y.extend(c)
 x=torch.stack(X).float()[:,None]
 if train or imgs is images:
  # independent rounding errors on quantized RGB channels
  x=x+torch.rand_like(x)*.65-.325
 # local content normalization and adjacent derivatives
 x=x[:,:,2:-2,2:-2]
 h=x-F.avg_pool2d(F.pad(x,(2,2,2,2),'reflect'),5,1)
 sd=h.square().mean((2,3),keepdim=True).clamp_min(.3).sqrt()
 h=(h/sd).clamp(-10,10); xx=(x-x.mean((2,3),keepdim=True))/(x.std((2,3),keepdim=True)+2)
 z=torch.cat([h,xx],1)
 if train:
  if rng.rand()<.5:z=z.flip([2])
  if rng.rand()<.5:z=z.transpose(2,3)
 return z,torch.tensor(Y,device='cuda')
class Inspector(nn.Module):
 def __init__(self):
  super().__init__();layers=[];a=2
  for b,st in [(48,1),(48,1),(64,2),(64,1),(96,2),(96,1),(96,2)]:
   layers+=[nn.Conv2d(a,b,3,stride=st,padding=1),nn.BatchNorm2d(b),nn.LeakyReLU(.1)];a=b
  self.seq=nn.Sequential(*layers);self.end=nn.Linear(a,nc)
 def forward(self,x):
  return self.end(self.seq(x).mean((2,3)))
model=Inspector().cuda().to(memory_format=torch.channels_last)
opt=torch.optim.AdamW(model.parameters(),lr=.001)
def assess():
 model.eval()
 def score(imgs,ids,reps):
  y=[];pr=[]
  for _ in range(reps):
   x,c=patches(imgs,ids)
   y.extend(c.cpu().tolist());pr.extend(model(x).softmax(-1).cpu().numpy())
  return np.asarray(y), np.asarray(pr)
 y,p=score(images,range(32,38),60)
 print('val accuracy',np.mean(y==p.argmax(1)),'mean own, nearest-confusion', [(names[j],round(p[y==j,j].mean(),2),names[np.bincount(p[y==j].argmax(1),minlength=nc).argmax()]) for j in range(nc)])
 tar=[]
 for i in range(len(T)):
  _,p=score(target,[i],5); tar.append(p.mean(0))
 def tops(v): return [(names[j],round(float(v[j]),3)) for j in np.argsort(-v)[:5]]
 print('source',tops(np.mean(tar,0)),'individual top', [tops(v)[:2] for v in tar],flush=True)
 model.train()
for st in range(1800):
 x,y=patches(images,range(32),train=True)
 with torch.enable_grad():
  logits=model(x);loss=F.cross_entropy(logits,y)
 opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 if st in (599,1199):opt.param_groups[0]['lr']*=.5
 if st in (599,1799):assess()

