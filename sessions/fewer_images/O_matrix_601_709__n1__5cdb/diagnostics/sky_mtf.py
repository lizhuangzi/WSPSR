"""Angular noise power in disjoint sky tiles, after planar detrending."""
import math, torch, numpy as np, torch.nn.functional as F, resolve as R
np.set_printoptions(precision=3,suppress=True)
x=R.to_t(R.targets()[0])*255
P=24
z=x.unfold(1,P,10).unfold(2,P,10).reshape(3,-1,P,P)
u=torch.arange(P,device='cuda').float()-(P-1)/2
yy,xx=torch.meshgrid(u,u,indexing='ij')
poly=torch.stack([xx*0+1,xx,yy,xx**2,xx*yy,yy**2]).flatten(1)
# Remove a fitted quadratic sky gradient from each tile.
v=z.flatten(2)
c=(v@poly.T)@torch.linalg.inv(poly@poly.T)
v=(v-c@poly).reshape_as(z)
mask=(z[0].amax((1,2))==0)&(v[1].std((1,2))<2.2)&(v[2].std((1,2))<3.0)
v=v[:,mask];levels=z[:,mask].mean((2,3))
print('tiles',v.shape)
hann=torch.hann_window(P,device='cuda');win=hann[:,None]*hann
a=torch.fft.fft2(v*win)/win.square().sum().sqrt()
freq=torch.fft.fftfreq(P,device='cuda');fy,fx=torch.meshgrid(freq,freq,indexing='ij')
radius=(fx**2+fy**2).sqrt()
# Model alias folds into the LR baseband from all relevant HR frequencies.
xx=torch.stack([fx+i for i in [-2,-1,0,1,2] for j in [-2,-1,0,1,2]])
yy=torch.stack([fy+j for i in [-2,-1,0,1,2] for j in [-2,-1,0,1,2]])
rad=(xx.square()+yy.square()).sqrt()
valid=(xx.abs()<=2)&(yy.abs()<=2)
coords=torch.arange(24,device='cuda')-11.5
powc=((coords/4).abs())
b=torch.where(powc<=1,1.5*powc**3-2.5*powc**2+1,torch.where(powc<2,-.5*powc**3+2.5*powc**2-4*powc+2,0));b/=b.sum()
B=(((xx[...,None]*coords*(math.pi/2)).cos()*b).sum(-1)*((yy[...,None]*coords*(math.pi/2)).cos()*b).sum(-1)).square()
sel=(radius>=.10)
def fit(meas,typ):
 # A separate radial latent spectrum absorbs isotropic blur. Fix its sampling
 # knots and only interpret the directional PSF parameters.
 par=torch.tensor([math.log(.23),math.radians(76),math.log(.08)],device='cuda',requires_grad=True)
 nodes=torch.linspace(2,-4,21,device='cuda').requires_grad_()
 opt=torch.optim.Adam([par,nodes],lr=.027)
 r=(rad/.075).clamp(0,19.99);i=r.long()
 with torch.enable_grad():
  for step in range(450):
   if step==290:
    for gr in opt.param_groups:gr['lr']=.009
   axis=par[1];s=par[0].exp().clamp(.045,.65)
   f=xx*axis.cos()+yy*axis.sin()
   angle=(-4*math.pi**2*s*f.square()).exp() if typ!='motion' else torch.sinc(f*(12*s).sqrt()).square()
   spec=((1+i-r)*nodes[i]+(r-i)*nodes[i+1]).exp()
   # A minimum isotropic optical footprint regularizes unconstrained alias tails.
   pred=(spec*valid*angle*(-4*math.pi**2*.075*rad.square()).exp()*(1 if typ=='gaussian' else B)).sum(0)+par[2].exp()
   # Spectral leakage from periodic Hann taper.
   for dim in [0,1]:
    pred=(pred.roll(-1,dim)+4*pred+pred.roll(1,dim))/6
   res=pred.clamp_min(.0001).log()-meas.clamp_min(.0001).log()
   loss=res[sel].square().mean()+.006*nodes.diff(n=2).square().mean()
   opt.zero_grad();loss.backward();opt.step()
 return np.round([s.item(),math.degrees(axis.item())%180,par[2].exp().item(),res[sel].square().mean().sqrt().item()],3)
for split in [levels[1]<65,levels[1]>=65]:
 if split.sum()<30:continue
 print('subset',int(split.sum()))
 for j in [1,2]:
  m=a[j,split].abs().square().mean(0)
  print('ch',j,'x/y powers at positive bins',m[0,3:13].cpu().numpy(),m[3:13,0].cpu().numpy())
  for name in ['gaussian','cubic','motion']:
   print(name,'extra variance, angle, floor, log RMS',fit(m,name))

