import torch, resolve as R, numpy as np
import torch.nn.functional as F
np.set_printoptions(precision=2,linewidth=180,suppress=True)
def feat(arr):
 vals=[]
 for a in arr:
  x=R.to_t(a); y=.299*x[0]+.587*x[1]+.114*x[2]
  z=y.unfold(0,64,32).unfold(1,64,32).reshape(-1,64,64)
  z=z-z.mean((1,2),keepdim=True);w=torch.hann_window(64,device='cuda')
  p=torch.fft.fftshift(torch.fft.fft2(z*w[:,None]*w[None,:]).abs().square(),dim=(-1,-2))
  p=(p+p.roll(1,-1).roll(1,-2).flip((-1,-2)))*.5
  v=F.avg_pool2d(F.pad(p[:,None],(2,2,2,2),'circular'),5,stride=4)[:,0].clamp_min(1e-10).log10()
  vals.append((v-v[:,7:10,7:10].mean((1,2),keepdim=True)).median(0).values.cpu().numpy())
 return np.array(vals)
t=feat(R.targets());b=feat([R.bicubic(x) for x in R.fit_hr(32)])
dt=t.mean(0)-b.mean(0)
print('residual logpower');print(dt);print('z');print(dt/(t.std(0)**2/9+b.std(0)**2/31+.00001)**.5)
for v in t:
 print('ratio diagonals',np.round(np.array([v[8+i,8+i]-v[8+i,8-i] for i in (1,2,3,4,5,6,7)]),2))
exec(open('work/scene.py').read()) if __import__('os').path.exists('work/scene.py') else None

