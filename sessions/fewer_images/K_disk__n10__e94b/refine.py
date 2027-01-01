import torch, numpy as np, resolve as R
code=open('work/identify.py').read()
exec(code[:code.index('def sample_grids')])
# Keep close candidates, including plausible physical blur + resampling variants.
kernels={k:kernels[k] for k in ['bicubic','bic+g1.35','Gauss1.9','disk3.25','disk3.5','bicLR0.45','triangle','boxLR0.6','disk3+g1.0']}
def smooth1d(k,sig):
 g=np.exp(-.5*(np.arange(-6,7)/sig)**2);g/=g.sum()
 return np.convolve(k,g,'same')
def blur2d(k,sig):
 g=np.exp(-.5*(np.arange(-6,7)/sig)**2);g/=g.sum()
 for ax in (0,1):k=sum(np.roll(k,i,ax)*a for i,a in zip(range(-6,7),g))
 return k
for sig in (1.15,1.5,1.85):
 lan=np.sinc(ss/4)*np.sinc(ss/12)
 put('lanczos+g'+str(sig),outer(smooth1d(lan,sig)))
for sig in (1.2,1.5):
 put('box+g'+str(sig),blur2d(box,sig))
for sig in (0.35,.65):
 put('disk3.4+g'+str(sig),blur2d(np.clip(3.9-r,0,1),sig))
# Soft circular shifted-edge disk vs a uniformly integrated square footprint.
for width in (5.5,6.5):
 put('square'+str(width),outer(np.clip(width/2+.5-np.abs(ss),0,1)))
# LR cross-shaped filter: can attenuate corners much more than axes
for nm,k in [('bic',outer(bc)),('box',box),('point',point)]:
 for a in (.065,.09,.115):
  tmp=(1-4*a)*k+a*(np.roll(k,4,0)+np.roll(k,-4,0)+np.roll(k,4,1)+np.roll(k,-4,1))
  put(nm+'cross'+str(a),tmp)
# A disk aperture blurred by area integration, and isotropic sinc antialiasing
for rr in (2.5,2.9):
 k=np.clip(rr+.5-r,0,1)
 k=sum(np.roll(k,(i,j),(0,1)) for i in (-1,0,1) for j in (-1,0,1))
 put('disk+box'+str(rr),k)
for cut in (.43,.48,.53):
 rt=torch.as_tensor(2*np.pi*cut*r/4)
 h=(torch.special.bessel_j1(rt)/rt).numpy()*np.exp(-.5*(r/3.5)**2)
 put('sinc'+str(cut),h)
names=list(kernels);nc=len(names)
def sample_grids():
 K=torch.tensor(np.array(list(kernels.values())),device='cuda',dtype=torch.float32)[:,None]
 imgs=[]
 for h in H:
  x=R.to_t(h)[:,None]*255
  # Quantize each component after filtering, exactly as in the supplied images.
  z=F.pad(x,(10,10,10,10),'reflect')
  chans=[]
  for k in K.split(5):
   c=F.conv2d(z,k,stride=4).round().clamp(0,255)
   chans.append((c[0]*.299+c[1]*.587+c[2]*.114).to(torch.float16))
  imgs.append(torch.cat(chans))
 return imgs
portion=code[code.index('images=sample_grids()'):code.index('def assess():')]
portion=portion.replace("if train or imgs is images:","if False:")
exec(portion)
def scores():
 model.eval()
 def signature(imgs,i,j=None):
  reps=3; vec=[]
  for _ in range(reps):
   if j is None: x,_=patches(imgs,[i],bs=128)
   else:x,_=patches([imgs[i][j:j+1]],[0],bs=128)
   vec.append(model(x).softmax(-1).mean(0))
  return torch.stack(vec).mean(0).cpu().numpy()
 ref=np.array([[signature(images,i,j) for i in range(32,38)] for j in range(nc)])
 t=np.array([signature(target,i) for i in range(10)])
 # Distance in the space of mean predicted patch-class probabilities; stabilize rare bins.
 means=ref.mean(1);var=ref.var(1).mean(0)/6+t.var(0)/10+.000008
 dist=lambda x: ((means-x)**2/var).mean(1)
 def ranks(x):
  ds=dist(x);return [(names[i],round(ds[i],2)) for i in np.argsort(ds)[:8]]
 print('target per scene', [ranks(v)[:2] for v in t]);print('all real',ranks(t.mean(0)),flush=True)
 for j in [1,3,4,10,20]:
  print('control',names[j],ranks(ref[j,:2].mean(0))[:3])
 model.train()
for st in range(4200):
 x,y=patches(images,range(32),bs=96,train=True)
 with torch.enable_grad():loss=F.cross_entropy(model(x),y)
 opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 if st in (1799,2999,3799):opt.param_groups[0]['lr']*=.5
 if st+1==4200:scores()

