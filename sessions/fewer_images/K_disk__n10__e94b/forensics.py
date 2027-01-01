import torch, numpy as np, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=2,linewidth=200,suppress=True)
ts=R.targets()
hs=R.fit_hr(32)
bs=[R.bicubic(h) for h in hs]
def inspect(imgs):
 hist=torch.zeros(5,256,device='cuda')
 edges=[]; means=[]; pct=[]
 pat=[]
 for a in imgs:
  x=R.to_t(a)[None]*255
  means.append(x.mean().item())
  pct.append(torch.quantile(x.flatten()[::16],torch.tensor([.1,.5,.9],device='cuda')).cpu().numpy())
  ma=F.max_pool2d(x,5,1); mi=-F.max_pool2d(-x,5,1); delta=ma-mi
  v=x[:,:,2:-2,2:-2].round().long()
  for j,t in enumerate([.1,1.1,3.1,8.1,256]):
   hist[j]+=torch.bincount(v[delta<t],minlength=256)
  y=(x*x.new_tensor([.299,.587,.114]).view(1,3,1,1)).sum(1)[0]
  for z in (y,y.T):
   d=z[:,1:]-z[:,:-1]
   for sign in (1,-1):
    s=d*sign
    p=s.unfold(1,9,1)[1:-1]
    c=p[:,:,4]
    # sharp isolated near-vertical steps, nearly constant along the edge
    m=(c>20)&(p.max(2).values==c)&(p[:,:,[0,1,7,8]].abs().amax(2)<.09*c)&((c.roll(1,0)-c).abs()<.10*c)&((c.roll(-1,0)-c).abs()<.10*c)
    if m.any(): edges.append((p[m]/c[m][:,None]).cpu().numpy())
  # spectral fingerprint using decorrelated adjacent bins: normalize spectra of small textured patches
  a=y[:y.shape[0]//32*32,:y.shape[1]//32*32].unfold(0,32,32).unfold(1,32,32).reshape(-1,32,32)
  a=(a-a.mean((1,2),keepdim=True))*torch.hann_window(32,device='cuda')[:,None]*torch.hann_window(32,device='cuda')[None,:]
  p=torch.fft.rfft2(a).abs().square(); f=torch.fft.fftfreq(32,device='cuda')
  r=(f[:,None]**2+f[:17][None,:]**2).sqrt()
  bins=[p[:,(r>i/32)&(r<=(i+2)/32)].mean(1).clamp_min(.01).log10() for i in range(2,22,2)]
  arr=torch.stack(bins,1)
  pat.append((arr[:,1:]-arr[:,:-1]).median(0).values.cpu().numpy())
 print('means',np.round(means,1),'median percentiles', np.mean(pct,0))
 for j in range(5):
  h=hist[j].cpu().numpy()
  smooth=np.convolve(h,np.ones(7)/7,'same')+1
  print('flat_hist',j,'count',int(h.sum()),'relative 10-129', np.round((h/smooth)[10:130],1))
 e=np.concatenate(edges)
 print('edges',len(e),'quantiles',np.quantile(e,[.1,.25,.5,.75,.9],axis=0))
 print('spectral increments',np.mean(pat,axis=0), 'scatter',np.std(pat,axis=0))
print('target');inspect(ts)
print('bicubic');inspect(bs)

