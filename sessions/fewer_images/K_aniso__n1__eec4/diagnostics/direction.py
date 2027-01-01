import resolve as R, numpy as np, torch, cv2
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=180)
x=R.to_t(R.targets()[0])*255
# Isolate high quality stationary sky patches and compute lag dependence of exceedances
for coord in [(0,0,336,510),(175,0,336,510),(0,0,160,510)]:
 y,l,b,r=coord
 p=F.unfold(x[None,:,y:b,l:r],16,stride=8)[0].T.reshape(-1,3,16,16)
 m=(p[:,0].amax((1,2))<=3)&(p[:,0].mean((1,2))<1.5)
 p=p[m]
 for j in [0,1,2]:
  z=p[:,j];v=torch.arange(16,device='cuda').float()-7.5
  d=z-z.mean((1,2),keepdim=True)
  d=d-(d*v).mean((1,2),keepdim=True)/v.square().mean()*v-(d*v[:,None]).mean((1,2),keepdim=True)/v.square().mean()*v[:,None]
  q=d[:,3:-3,3:-3]
  print(coord[:2],j,'corr',np.round([[float((q*d[:,3+y:13+y,3+i:13+i]).mean()/q.square().mean()) for i in range(-3,4)] for y in range(0,4)],3))
# Per-angle high frequency transfer relative to lower freq along same direction
def spectrum(a):
 p=F.unfold(R.to_t(a)[None],48,stride=20)[0].T.reshape(-1,3,48,48)
 lum=(p*torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]).sum(1)
 w=torch.hann_window(48,device='cuda')
 ft=torch.fft.fftshift(torch.fft.fft2((lum-lum.mean((1,2),keepdim=True))*w*w[:,None]).abs().square(),dim=(-2,-1))
 # select textured patches only
 s=ft[lum.std((1,2))>.05]
 v=torch.arange(-24,24,device='cuda')/48;dy,dx=torch.meshgrid(v,v,indexing='ij'); ang=torch.atan2(dy,dx);rad=(dy**2+dx**2).sqrt()
 out=[]
 for theta in range(0,180,15):
  a=(ang-theta*np.pi/180).sin().abs()<np.sin(10*np.pi/180)
  groups=[s[:,a&(rad>lo)&(rad<hi)].mean(1) for lo,hi in [(0.12,.23),(.24,.34),(.36,.43),(.44,.50),(.5,.62)]]
  out.append([round(float((g/groups[0]).log10().median()),3) for g in groups[1:]])
 return np.array(out)
print('target',spectrum(R.targets()[0]))
S=np.stack([spectrum(R.bicubic(h)) for h in R.fit_hr(24)])
print('generic median',np.nanmedian(S,0),'diff',spectrum(R.targets()[0])-np.nanmedian(S,0))
# Track marginal red in half-sized subsets of sky, variance, symmetry of dim pixels
for sy,sx in [(0,0),(0,300),(160,0),(160,380)]:
 z=x[0,sy:sy+56,sx:sx+100]
 print('red hist',sy,sx,torch.bincount(z.round().long().flatten())[:10].tolist())

