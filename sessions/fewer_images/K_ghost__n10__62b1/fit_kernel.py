import resolve as R, numpy as np, torch, math
import torch.nn.functional as F
from scipy.optimize import least_squares
np.set_printoptions(precision=3,suppress=True)
torch.set_num_threads(1)
def spec(im,N,s):
    a=R.to_t(im)
    y=.299*a[0]+.587*a[1]+.114*a[2]
    a=y.unfold(0,N,s).unfold(1,N,s).reshape(-1,N,N)
    w=torch.hann_window(N,device='cuda')
    z=torch.fft.fft2((a-a.mean((1,2),keepdim=True))*w[None,:]*w[:,None]).abs().square()
    return (z/(z.flatten(1).mean(1)[:,None,None]+1e-6)).mean(0).cpu().numpy()
N=48
hs=R.fit_hr(38); t=R.targets()
ref=np.mean([spec(h,4*N,4*N//2) for h in hs],0)
tar=np.stack([spec(im,N,N//2) for im in t])
ref=(ref+np.swapaxes(ref,0,1)+np.roll(ref[::-1],1,0)+np.swapaxes(np.roll(ref[::-1],1,0),0,1))/4
ref/=ref[4,3]
ref=ref.reshape(4,N,4,N)
fy=np.fft.fftfreq(4*N)[:,None];fx=fy.T
y=np.fft.fftfreq(N)[:,None];x=y.T
r=np.sqrt(y*y+x*x)
mask=(r>.105)
ang=np.arctan2(y,x)
def calc(p,kind):
    sx,sy,smooth=p[:3]
    if kind=='gauss':
        amp=np.exp(-2*np.pi**2*((sx*fx+sy*fy)**2+smooth**2*(fx**2+fy**2)))
    elif kind=='line':
        amp=np.sinc(sx*fx+sy*fy)*np.exp(-2*np.pi**2*smooth**2*(fx**2+fy**2))
    elif kind=='double':
        amp=np.cos(np.pi*(sx*fx+sy*fy))*np.exp(-2*np.pi**2*smooth**2*(fx**2+fy**2))
    elif kind=='box':
        amp=np.sinc(sx*fx+sy*fy)*np.sinc(smooth*(-sy*fx+sx*fy)/np.hypot(sx,sy))
    elif kind=='discrete':
        # rasterized motion kernel, box-integrated trajectory
        v=np.linspace(-.5,.5,257);ix=np.rint(v*sx);iy=np.rint(v*sy)
        amp=sum(n*np.cos(2*np.pi*(fx*xx+fy*yy)) for (xx,yy),n in zip(*np.unique(np.stack([ix,iy],1),axis=0,return_counts=True)))/257
        amp*=np.exp(-2*np.pi**2*smooth**2*(fx**2+fy**2))
    pred=(ref*amp.reshape(4,N,4,N)**2).sum((0,2))
    return pred
def fit(target,kind,p0):
    z=np.log(target+1e-20)
    def fun(p):
        pred=calc(p,kind)
        res=(np.log(pred+1e-16)-z+p[3]+p[4]*np.log(r+.01)+p[5]*np.cos(2*ang)+p[6]*np.sin(2*ang))[mask]
        return res
    ans=least_squares(fun,[*p0,0,0,0,0],bounds=([0,0,0,-40,-2,-1,-1],[16,16,4,40,2,1,1]),max_nfev=40)
    return np.sqrt(np.mean(ans.fun**2)),ans.x
for kind,p0 in [('gauss',[1.6,1.6,.5]),('line',[6,6,.5]),('double',[2,2,.7]),('box',[6,6,1.5])]:
    for i,target in enumerate([tar.mean(0),*tar]):
        err,pars=fit(target,kind,p0)
        print(kind,i-1,round(err,3),np.round(pars,2))

