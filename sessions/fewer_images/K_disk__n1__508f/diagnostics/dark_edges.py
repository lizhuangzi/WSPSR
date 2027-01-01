import numpy as np,torch,cv2,resolve as R
import torch.nn.functional as F
from scipy.optimize import least_squares
from scipy.special import ndtr
np.set_printoptions(precision=3,suppress=True)
a=R.targets()[0]
v=R.to_t(a)[None]*255
for ch in range(3):
    p=v[:,ch:ch+1]
    for t in [2,10,30,60,100]:
        m=F.max_pool2d(p,3,1,1)-p
        mask=(m>=t)&(p<6)
        print('dark edge',ch,t, torch.bincount(p[mask].round().long(),minlength=6).tolist(),flush=True)
# PSD fit in sky after subtracting planes and skipping DC to exclude gradients.
w=torch.hann_window(24,device='cuda')
bins=torch.fft.fftfreq(24,device='cuda')
xx,yy=torch.meshgrid(bins,bins,indexing='ij')
rr=xx**2+yy**2
for region in [a[3:48,5:505],a[180:250,4:64],a[180:247,450:507]]:
    t=R.to_t(region)*255
    v=t.unfold(1,24,6).unfold(2,24,6).reshape(3,-1,24,24)
    q=torch.arange(24,device='cuda')-11.5
    v=v-v.mean((-2,-1),keepdim=True)
    for g in [q.view(24,1),q.view(1,24)]:
        v=v-(v*g).mean((-2,-1),keepdim=True)*g/q.square().mean()
    p=torch.fft.fft2(v*w[:,None]*w[None,:]).abs().square().mean(1)/w.square().sum().square()
    mask=(rr>.09**2)
    for c in range(3):
        f=rr[mask].cpu().numpy(); pv=p[c][mask].cpu().numpy()
        nx=xx[mask].cpu().numpy();ny=yy[mask].cpu().numpy()
        def power(s):return sum(np.exp(-4*np.pi**2*s**2*((nx+i)**2+(ny+j)**2)) for i in [-1,0,1] for j in [-1,0,1])
        fun=lambda theta: np.log(theta[2]+theta[1]*power(theta[0]))-np.log(pv+1e-8)
        opt=least_squares(fun,[.6,1,.083],bounds=([.1,.0001,.001],[2,100,1]),loss='soft_l1')
        print('sky shape',c,'gauss lr sigma, power, floor',opt.x)
# Look at symmetric isolated transitions between almost-clipped values toward midrange.
for j in [0,1,2]:
    x=a[:,:,j]
    for q in [x,x.T]:
        u=np.lib.stride_tricks.sliding_window_view(q,7,axis=1).astype(float).reshape(-1,7)
        u=np.row_stack([u,u[:,::-1]])
        m=(u[:,:2].max(1)<=3)&(u[:,4]>55)&(u[:,2]<12)&(u[:,3]>15)&(u[:,3]<u[:,4]-.1*u[:,4])
        if m.sum(): print('black onset',j,m.sum(),np.quantile(u[m],[.05,.5,.95],axis=0))

