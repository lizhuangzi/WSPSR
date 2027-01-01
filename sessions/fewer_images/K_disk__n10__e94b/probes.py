import numpy as np, torch, cv2, resolve as R
import torch.nn.functional as F
def probe(arr):
 gg=[]; stats=[]
 for a in arr:
  x=R.to_t(a)[None]
  g=F.adaptive_avg_pool2d(x, (5,5))[0]; g=g/(g.mean(dim=(1,2),keepdim=True)+.001)
  gg.append(g.mean(0).cpu().numpy())
  y=x.mean(1)[0]; edge=y[:y.shape[0]//8].mean()+y[-y.shape[0]//8:].mean(); ratio=float(edge/(2*y.mean()))
  stats.append([round(float(y.mean()),3),round(float(y.std()),3),round(ratio,3),round(float(x.max()),3)])
 print('grid',np.round(np.mean(gg,0),2));print('stats',stats)
ts=R.targets();probe(ts);probe([R.bicubic(a) for a in R.fit_hr(30)])
out=[]
for a in ts:
 x=cv2.resize(a,(255,170),interpolation=cv2.INTER_AREA)
 out.append(x)
cv2.imwrite('work/contact.jpg',cv2.cvtColor(np.vstack([np.hstack(out[i:i+2]) for i in range(0,10,2)]),cv2.COLOR_RGB2BGR))

import numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,linewidth=190,suppress=True)
def calc(a):
 x=R.to_t(a); y=(.299*x[0]+.587*x[1]+.114*x[2])*255
 rows=[]
 for z in (y,y.flip([0]),y.T,y.T.flip([0])):
  d=z[1:18]-z[:17]
  s=d.unfold(1,24,12)
  e=s.square().mean(-1)
  base=e[2:8].mean(0)
  m=base>3
  vals=((e[:,m]+1)/(base[m]+1)).log()
  if m.any():rows.append(vals[:4].mean(-1).cpu().numpy())
  else:rows.append(np.full(4,np.nan))
 return rows
def measure(arr):
 a=np.array([calc(x) for x in arr]); print('by side',np.round(np.nanmean(a,0),2), 'TL-BR',np.round(np.nanmean(a[:,[0,2]]-a[:,[1,3]],(0,1)),3),'individual',np.round(np.nanmean(a[:,[0,2]]-a[:,[1,3]],1)[:,0],2))
print('target');measure(R.targets()); h=R.fit_hr(26)
print('bic');measure([R.bicubic(a) for a in h])
for delta in (0, .5,1.5,2.5,3):
 out=[]
 s=torch.arange(-8,12,device='cuda')-delta;k=torch.exp(-.5*(s/2)**2);k=k/k.sum()
 for a in h:
  x=R.to_t(a)[None];x=F.pad(x,(8,8,8,8),'reflect')
  b=F.conv2d(x,(k[:,None]*k[None,:])[None,None].repeat(3,1,1,1),groups=3,stride=4)
  out.append(R.to_img(b[0]))
 print('gaussian center',delta);measure(out)

import numpy as np, torch, resolve as R, cv2
import torch.nn.functional as F
np.set_printoptions(precision=3,linewidth=190,suppress=True)
exec(open('work/kernels.py').read().split("report('target'")[0])
# Signed edge spread, monotone edges sharpness, finest textures, pixel-grid periodicities.
def scan(arr):
 out=[]; angles=[]
 for a in arr:
  x=R.to_t(a); y=(.299*x[0]+.587*x[1]+.114*x[2])*255
  px=y.unfold(0,16,8).unfold(1,16,8).reshape(-1,16,16); w=torch.hann_window(16,device='cuda')
  fr=torch.fft.fft2((px-px.mean((-1,-2),keepdim=True))*w[:,None]*w[None,:]).abs().square()
  v=fr.mean((1,2)).clamp_min(.01); p0=fr[:,7:10,7:10].mean((1,2))/v
  diff=(px[:,:,1:]-px[:,:,:-1]).abs().mean((1,2))
  out.append([*torch.quantile(p0[diff>1],px.new_tensor([.05,.25,.5,.75,.95])).log10().tolist()])
  # angle-dependent normalized spectra, annular decay, localized orientations
  s=[]
  for z in (y,y.T):
   d=(z[:,1:]-z[:,:-1]).unfold(1,11,1)[2:-2]; c=d[:,:,5]; av=c.abs()
   m=(av>15)&((d[:,:,[0,1,2,8,9,10]].abs().amax(2))<.07*av)&((d[:,:,3]+d[:,:,7]).abs()<.18*av)&(d[:,:,4]*c>-.06*av**2)&(d[:,:,6]*c>-.06*av**2)&(d.abs().amax(2)<=av)
   # edge ramp width for each transition
   ep=d[m]/c[m][:,None]
   if len(ep):
    side=ep[:,4]+ep[:,6]
    s.append(torch.quantile(side,px.new_tensor([.01,.05,.25,.5,.75])).tolist())
  if s:angles.append(np.mean(s,0))
 print('corner quantiles',np.round(np.mean(out,0),3),'edge widths',np.round(np.mean(angles,0),3))
def render(k):
 k=k/k.sum()
 if k.ndim==1:k=k[:,None]*k[None,:]
 n=len(k);p=(n-4)//2
 return [R.to_img(F.conv2d(F.pad(R.to_t(a)[None],(p,p,p,p),'reflect'),torch.tensor(k,dtype=torch.float32,device='cuda')[None,None].expand(3,-1,-1,-1),stride=4,groups=3)[0]) for a in H]
def run(name,arr):
 rr=np.mean([sig(a)[:12] for a in arr],axis=0)
 print(name,'axis diag',rr[4:],end=' ');scan(arr)
run('target',T)
s=np.arange(-9.5,10);u,v=np.meshgrid(s,s);r=(u*u+v*v)**.5
# disk, defocus prefilter then integration, generalized Gaussian (supergauss) and radial windowed sinc
for name,k in [('bic',bc),('g2',ks['g2.0']),('bg1.4',ks['bg1.4'])]+[('disk'+str(radius),np.clip(radius+.5-r,0,1)) for radius in (2.5,3,3.5,4.,4.5)]+[('power'+str(beta)+'/'+str(t),np.exp(-(r/t)**beta)) for beta in (3,4) for t in (3.1,3.5)]:
 run(name,render(k))

