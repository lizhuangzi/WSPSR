import numpy as np, torch, resolve as R
import torch.nn.functional as F
from scipy.optimize import least_squares
# Separate the dominant edge and weaker echo, jointly using straight edges with differing normals.
np.set_printoptions(precision=3,suppress=True)
from scipy.special import ndtr
im=R.targets()[0]
edges=[]
for tr,lo,hi,s,b,r0 in [(0,185,285,.078,74.43,235),(0,185,285,.073,90.78,235),(0,185,285,-.046,425.23,235),(0,185,285,-.052,441.23,235),(1,325,390,-.694,185.35,359.5),(0,210,310,-.338,195.6,262.5),(0,210,310,.358,310.46,262.5),(1,109,170,.093,138.06,138)]:
 a=im.transpose(1,0,2) if tr else im
 r=np.arange(lo,hi);rc=r-r0;center=s*rc+b
 xx=center.astype(int)[:,None]+np.arange(-5,7); yy=a[r[:,None],xx].astype(float)
 def resid(p):
    m,k,sg,delta,alpha,sg2=p
    v=xx-center[:,None]-m*rc[:,None]-k
    h=(1-alpha)*ndtr(v/sg)+alpha*ndtr((v-delta)/sg2)
    X=np.stack([np.ones_like(v),h,v*(1-h),v*h],2)
    return ((X@np.linalg.pinv(X))@yy-yy).flatten()
 f=least_squares(resid,[0,0,.4,-1,.3,.5],bounds=([-.08,-3,.08,-3,.05,.08],[.08,3,2.5,1,.65,2.5]),loss='soft_l1',f_scale=2)
 print('edge',tr,round(b,1),'sg1,delay,alpha,sg2',np.round(f.x[2:],3),'cost',round(f.cost/yy.size,2),flush=True)
# Compute comparable bright-signal spectra and dark-field statistics using candidate kernels.
y,x=torch.meshgrid(torch.arange(24,device='cuda')-9.5,torch.arange(24,device='cuda')-9.5,indexing='ij')
def kern(name,sx,sy,dx=5,dy=3,alpha=.3):
 def base(x,y):
    if name=='gauss': return torch.exp(-.5*((x/sx).square()+(y/sy).square()))
    if name=='area': return ((x.abs()<=1.5)&(y.abs()<=1.5)).float()
    if name=='squareblur':
        c=lambda t,s: .5*(torch.erf((t+2)/(s*2**.5))-torch.erf((t-2)/(s*2**.5)))
        return c(x,sx)*c(y,sy)
    if name=='cubic':
        def k(t):
            z=t.abs()/4
            return torch.where(z<=1,1.5*z**3-2.5*z**2+1,torch.where(z<2,-.5*z**3+2.5*z**2-4*z+2,0))
        return k(x)*k(y)
 k0,k1=base(x,y),base(x-dx,y-dy)
 return k0/k0.sum()*(1-alpha)+alpha*k1/k1.sum()
def sim(x,k):
 return F.conv2d(F.pad(x,(8,12,8,12),mode='reflect'),k.expand(3,1,-1,-1).contiguous(),stride=4,groups=3)[0].round().clamp(0,255)
# Reuse profile functions verbatim
import inspect
src=open('work/footprint_check.py').read()
exec(src[src.index('def noises'):src.index("print('target red floor")])
exec(src[src.index('def fn'):src.index("print('target directional")])
a=R.targets()[0]
print('target',noises(R.to_t(a)*255),fn(a))
samples=[]
for h in R.fit_hr(16):
 h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
 for h0 in (h,h[:,::-1]):
    t=R.to_t(h0)[None]*255
    samples.append((t+torch.randn_like(t)*2.8).clamp(0,255))
black=(torch.randn(1,3,1080,1600,device='cuda')*2.8).clamp(0,255)
for name,s,dx,dy in [('area',0,5,3),('area',0,5,4),('area',0,4,4),('squareblur',.7,5,3),('gauss',1,5,3),('gauss',1.3,5,3),('gauss',1.5,5,3),('gauss',1.4,5,4),('cubic',1,5,3)]:
 k=kern(name,s,s,dx,dy)
 ds=[]
 for q in samples:
    ds.append(fn(sim(q,k).permute(1,2,0).byte().cpu().numpy()))
 print(name,s,dx,dy,'noise',noises(sim(black,k)),'spectrum',np.round(np.median(ds,axis=0),3),flush=True)

