import resolve as R
import torch as T, numpy as np
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=160)
D='cuda'
N=48
def power(im,n):
    x=R.to_t(im)
    y=(.299*x[0]+.587*x[1]+.114*x[2])
    patches=y.unfold(0,n,n//2).unfold(1,n,n//2).reshape(-1,n,n)
    win=T.hann_window(n,device=D)
    patches=(patches-patches.mean((1,2),keepdim=True))*win[:,None]*win[None,:]
    return T.fft.fft2(patches).abs().square().mean(0)
hr=T.stack([power(im,N*4) for im in R.fit_hr(32)])
tar=T.stack([power(im,N) for im in R.targets()])
u=T.fft.fftfreq(N*4,device=D)[None,:]
v=u.T
fy=T.fft.fftfreq(N,device=D)[:,None]
fx=fy.T
rad=(fx**2+fy**2).sqrt()
low=(rad>.045)&(rad<.14)
mask=(rad>.07)
def relative(p):
    p=p.clamp_min(1e-12).log10()
    return (p-p[:,low].mean(1)[:,None,None]).mean(0)
ta=relative(tar)
def ft_1d(w,f):
    t=T.arange(len(w),device=D)-(len(w)-1)/2
    return (w[:,None]*T.cos(2*np.pi*t[:,None]*f[None,:])).sum(0)
xc=T.arange(16,device=D)-7.5
sc=xc.abs()/4
wc=T.where(sc<1,1.5*sc**3-2.5*sc**2+1,-.5*sc**3+2.5*sc**2-4*sc+2)/4
c=ft_1d(wc,u[0]); bic=c[None,:]*c[:,None]
def box(size):
    return T.sinc(size*u)*T.sinc(size*v)/(T.sinc(u)*T.sinc(v))
def fit(btype,typ,drift):
    init=[1.,4.,3.,.28,.95,0.]
    p=T.tensor(init,device=D,requires_grad=True)
    opt=T.optim.Adam([p],lr=.045)
    for i in range(221):
        width,dx,dy,alpha,spread,slope=p
        if btype=='cubic': base=bic
        elif btype=='area': base=box(4.)
        elif btype=='box': base=box(width)
        elif btype=='gauss': base=T.exp(-2*np.pi**2*(u*u+v*v)*width.square())
        elif btype=='linear': base=T.cos(np.pi*u)*T.cos(np.pi*v)
        else: base=1.
        arg=dx*u+dy*v
        if typ=='two': m=1-4*alpha*(1-alpha)*T.sin(np.pi*arg).square()
        elif typ=='line': m=T.sinc(arg).square()
        elif typ=='gauss': m=T.exp(-2*np.pi**2*arg.square())
        elif typ=='twolr': m=1-4*alpha*(1-alpha)*T.sin(np.pi*(4*u+4*v)).square()
        else: m=1.
        ah=hr*base**2*m
        pred=relative(ah.reshape(-1,4,N,4,N).sum((1,3)))
        nuisance=slope*(rad.clamp_min(.04)/.09).log10() if drift else 0.
        err=pred+nuisance-ta
        loss=err[mask].square().mean() + (.07*slope.square() if drift else 0.)
        if i==220: break
        with T.enable_grad(): pass
        opt.zero_grad(); loss.backward(); opt.step()
        with T.no_grad():
            p[0].clamp_(.05,7);p[3].clamp_(.025,.49);p[5].clamp_(-.35,.35)
    print(btype,typ,'slope?',drift,'rms',round(loss.sqrt().item(),4),'pars',p.detach().cpu().numpy().round(3),flush=True)
    return loss.item(),pred.detach()
with T.enable_grad():
    for drift in (False,True):
        rows=[]
        for btype in ('gauss','box','area','cubic','linear','point'):
            for typ in ('two','line','gauss','twolr'):
                if typ=='twolr' and btype not in ('gauss','box','cubic'): continue
                rows.append((fit(btype,typ,drift),btype,typ))
        (score,pred),bt,ty=min(rows,key=lambda x:x[0][0])
        print('best',bt,ty, 'residual')
        print((ta-pred).roll((N//2,N//2),(0,1))[::4,::4].cpu().numpy().round(2))
