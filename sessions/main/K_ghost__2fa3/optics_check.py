import resolve as R, torch as T, numpy as np
from pathlib import Path
import sys
sys.path.insert(0,'work')
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=140)
D='cuda'
N=48

def spectra(im,n):
    x=R.to_t(im)
    x=x.unfold(1,n,n//2).unfold(2,n,n//2).reshape(3,-1,n,n)
    win=T.hann_window(n,device=D)
    f=T.fft.fft2((x-x.mean((-1,-2),keepdim=True))*win[:,None]*win[None,:])
    power=f.abs().square().mean(1)
    cross=(f[[0,2]]*f[1:2].conj()).mean(1)/(power[[0,2]]*power[1:2]).clamp_min(1e-15).sqrt()
    return power,cross
hrs=R.fit_hr(32)
ts=R.targets()
groups=[]
for ims,n in [(hrs,4*N),(ts,N),([degrade(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in hrs],N)]:
    p,c=map(T.stack,zip(*[spectra(im,n) for im in ims]))
    groups.append(p)
    if n==N:
        print('coherence real/imag at frequencies (x .10-.31 then y .10-.31) R/G, B/G',flush=True)
        for s in [c[:,:,[0,1,-1],5:16],c[:,:,5:16,:][:,:,:,[0,1,-1]]]:
            z=s.mean((2,3))
            print('mean',z.mean(0).cpu().numpy(),'imag SE',z.imag.std(0).cpu().numpy()/np.sqrt(len(c)))
H,TG,SM=groups
u=T.fft.fftfreq(N*4,device=D)[None,:]
v=u.T
fy=T.fft.fftfreq(N,device=D)[:,None]
fx=fy.T
rad=(fx**2+fy**2).sqrt()
low=(rad>.045)&(rad<.14)
mask=(rad>.07) & (fx.abs()>.03) & (fy.abs()>.03)
def rel(p):
    p=p.clamp_min(1e-12).log10()
    return (p-p[:,low].mean(1)[:,None,None]).mean(0)
def fit(h,ta,flex):
    p=T.tensor([.97,4.57,3.72,.292,.97,1.,1.,0.,0.,0.],device=D,requires_grad=True)
    opt=T.optim.Adam([p],lr=.017)
    for step in range(360):
        w1,dx,dy,alpha,w2,ar1,ar2,rho1,rho2,tilt=p
        if not flex:
            w2,ar1,ar2,rho1,rho2=w1,1.,1.,0.,0.
        a=(1-alpha)*T.exp(-2*np.pi**2*w1.square()*(u*u*ar1+v*v/ar1+2*u*v*rho1))
        b=alpha*T.exp(-2*np.pi**2*w2.square()*(u*u*ar2+v*v/ar2+2*u*v*rho2))
        m=a*a+b*b+2*a*b*T.cos(2*np.pi*(dx*u+dy*v))
        pred=rel((h*m).reshape(-1,4,N,4,N).sum((1,3)))
        err=pred-ta
        loss=err[mask].square().mean()
        if step==359: break
        opt.zero_grad();loss.backward();opt.step()
        with T.no_grad():
            p[0].clamp_(.25,2.5);p[3].clamp_(.15,.43);p[4].clamp_(.25,2.5)
            p[5:7].clamp_(.6,1.6);p[7:9].clamp_(-.5,.5)
    return loss.item()**.5,p.detach().cpu().numpy().round(3)
with T.enable_grad():
    for ch in range(3):
        for fold in ('full','even','odd','model'):
            sl=slice(None) if fold in ('full','model') else slice(int(fold=='odd'),None,2)
            h=H[sl,ch]; ta=rel((SM if fold=='model' else TG)[sl,ch])
            for flex in (False,True):
                e,p=fit(h,ta,flex)
                print(ch,fold,flex,round(e,4),p,flush=True)

# Sign of edge transitions tests whether the weaker image was mixed in linear light.
def stats(im):
    x=R.to_t(im)
    y=.299*x[0]+.587*x[1]+.114*x[2]
    d=(y-T.roll(y,(1,1),(0,1)))[4:-4,4:-4]
    a,b=d[1:,1:],d[:-1,:-1]
    v=[]
    for s in (1.,-1.):
        u=(a*s).clamp_min(0.)
        w=(b*s).clamp_min(0.)
        for thr in (.05,.16,.32):
            mask=(u+w)>thr
            if mask.sum()<50: v.append(np.nan);continue
            u0,w0=u[mask],w[mask]
            val=((u0*w0)*(w0.square()-u0.square())).mean()/(.5*(w0**4+u0**4).mean()+1e-10)
            v.append(val.item())
    return v
print('target edge order',np.nanmedian([stats(i) for i in ts],0))
for gamma in (1,1.6,2.2):
    arr=[]
    for h in hrs:
        h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        # Use float optical mixing to avoid any pre-quantization at low brightness.
        import torch.nn.functional as F
        u=T.arange(-9,10,device=D);yy,xx=T.meshgrid(u,u,indexing='ij')
        def g(x,y):
            a=T.exp(-((xx-x)**2+(yy-y)**2)/(2*.97**2));return a/a.sum()
        k=.708*g(-.85,.25)+.292*g(3.72,3.97)
        x=R.to_t(h).pow(gamma)[:,None]
        z=F.conv2d(F.pad(x,(9,9,9,9),'reflect'),k[None,None],stride=4)[:,0].clamp_min(0).pow(1/gamma)
        arr.append(stats(R.to_img(z)))
    print('gamma',gamma,np.nanmedian(arr,0),flush=True)
