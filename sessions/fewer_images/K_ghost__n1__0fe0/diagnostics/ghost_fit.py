import numpy as np, torch, resolve as R
import torch.nn.functional as F
x=R.to_t(R.targets()[0]).double()*255
x=F.pad(x[None],(16,16,16,16),mode='reflect')[0]
H,W=x.shape[1:]
fy=torch.fft.fftfreq(H,device='cuda')[:,None]
fx=torch.fft.rfftfreq(W,device='cuda')[None,:]
X=torch.fft.rfft2(x)
def recover(a,dx,dy):
 h=(1-a)+a*torch.exp(-2j*torch.pi*(fx*dx+fy*dy))
 return torch.fft.irfft2(X/h,s=(H,W))[:,20:-20,20:-20]
def measure(v):
 gx=v[:,1:,1:]-v[:,1:,:-1];gy=v[:,1:,1:]-v[:,:-1,1:]
 mag=(gx.square()+gy.square()).sum(0).sqrt()
 r=v[0];g=v[1];b=v[2]
 # Detect contradictions near known saturated sky
 orig=x[:,20:-20,20:-20]
 sky=F.max_pool2d((orig[0:1,None]>4).double(),13,1,6)[0,0]>0
 sky &= F.max_pool2d((orig[0:1,None]<3).double(),7,1,3)[0,0]>0
 return [float((mag+.2).sqrt().mean()/mag.square().mean().pow(.25)),float(mag.mean()/mag.square().mean().sqrt()),float((-r[sky]-1).clamp_min(0).mean()),float((v-256).clamp_min(0).mean()),float(r[sky].quantile(.005))]
def diag(v):
 a=v[:,2:,2:]-v[:,1:-1,1:-1]
 b=v[:,1:-1,:-2]-v[:,2:,1:-1]
 return float(a.abs().mean()/b.abs().mean())
print('base',measure(recover(0,0,0)))
for sgn in [1,-1]:
 for d in [.75,1.,1.25]:
    for alpha in [.17,.25,.32]:
        v=recover(alpha,d*sgn,d*sgn)
        print(sgn,d,alpha,np.round(measure(v),5),round(diag(v),3))
# Fit long straight borders allowing a sharp primary step and a physically displaced echo.
from scipy.special import ndtr
from scipy.optimize import least_squares
im=R.targets()[0]
for tr,lo,hi,s,b,r0 in [(0,185,285,.078,74.43,235),(0,185,285,.073,90.78,235),(0,185,285,-.046,425.23,235),(0,185,285,-.052,441.23,235),(1,115,185,.684,185.5,149.5),(1,325,390,-.694,185.35,359.5),(0,210,310,-.338,195.6,262.5)]:
 a=im.transpose(1,0,2) if tr else im
 r=np.arange(lo,hi);rc=r-r0;center=s*rc+b
 xx=center.astype(int)[:,None]+np.arange(-5,7); yy=a[r[:,None],xx].astype(float)
 def resid(p):
    m,k,sg,delta,alpha=p
    v=xx-center[:,None]-m*rc[:,None]-k
    h=(1-alpha)*ndtr(v/sg)+alpha*ndtr((v-delta)/sg)
    X=np.stack([np.ones_like(v),h,v*(1-h),v*h],2)
    return ((X@np.linalg.pinv(X))@yy-yy).flatten()
 fits=[]
 for d in [-1,1]:
    f=least_squares(resid,[0,0,.45,d,.23],bounds=([-.06,-3,.05,-3,.02],[.06,3,2.5,3,.55]),loss='soft_l1',f_scale=2)
    fits.append((f.cost,f.x))
 cost,p=min(fits,key=lambda z:z[0])
 print('edge',tr,b,'sigma,delay,alpha',np.round(p[2:],3),'cost',round(cost/yy.size,2),flush=True)

