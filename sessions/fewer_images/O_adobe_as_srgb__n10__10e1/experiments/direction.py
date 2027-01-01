import sys
sys.path.insert(0,'work')
from degrade import degrade
import torch, numpy as np, cv2, resolve as R
np.set_printoptions(precision=3,linewidth=180,suppress=True)
def metric(a):
 x=R.to_t(a)
 y=x[0]*.299+x[1]*.587+x[2]*.114
 n=48
 p=y.unfold(0,n,24).unfold(1,n,24).reshape(-1,n,n)
 win=torch.hann_window(n,device='cuda'); w=win[:,None]*win[None,:]
 s=torch.fft.fft2((p-(p*w).sum((1,2))[:,None,None]/w.sum())*w).abs().square()
 f=torch.fft.fftfreq(n,device='cuda')
 fy,fx=torch.meshgrid(f,f,indexing='ij')
 r=(fy**2+fx**2).sqrt()
 strong=s[:,(r>.12)&(r<.35)].mean(1)
 s=s[strong>strong.median()]
 th=torch.atan2(fy,fx)
 out=[]
 for ang in np.arange(8)*np.pi/8:
  m=(th-ang).cos().abs()>.976
  vals=torch.stack([s[:,m&(r>=lo)&(r<hi)].mean(1).clamp_min(1e-10).log10() for lo,hi in [(0.09,.15),(.18,.25),(.29,.36),(.41,.48)]],dim=-1)
  out.append((vals[:,2:]-vals[:,1:2]).median(0).values.cpu().numpy())
 return np.stack(out).T
b=R.fit_hr(36)
gt=np.array([metric(a) for a in R.targets()])
s=np.array([metric(degrade(h)) for h in b])
print('target per image high/mid, angle 0,22.5,...157.5',gt[:,1,:])
print('mean target minus model',gt.mean(0)-s.mean(0))
print('model per-image sd',s.std(0))
print('directionally centered diff',(gt-gt.mean(2,keepdims=True)).mean(0)-(s-s.mean(2,keepdims=True)).mean(0))
print('R.compare')
R.compare(degrade,n=32)

