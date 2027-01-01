import numpy as np, torch,cv2,resolve as R
import torch.nn.functional as F
from scipy.special import ndtr
from scipy.optimize import least_squares
np.set_printoptions(precision=3,suppress=True,linewidth=200)
a=R.targets()[0]
# Trace profiles over solid edge extending across a number of scanlines,
# choose channel with high contrast, allow a separate offset per scanline, and separate sloping plateaus.
def rod(a,rg,hfun,chan,orient=""):
    xs=np.arange(-5,7)
    ys=np.arange(*rg); base=np.array([round(hfun(y)) for y in ys]); n=len(ys)
    v=a[ys[:,None],base[:,None]+xs[None],chan].astype(float)
    norm=np.median(v[:,-3:].mean(1)-v[:,:3].mean(1))
    if abs(norm)<15: return
    def res(p):
        mu,w=p[:n,None],p[n]
        bg,amp,sl=p[n+1:].reshape(3,n,1)
        return ((bg+(amp+sl*(xs-mu))*ndtr((xs-mu)/w)-v)).ravel()
    p=np.r_[np.zeros(n),.7,v[:,:3].mean(1),v[:,-3:].mean(1)-v[:,:3].mean(1),np.zeros(n)]
    fit=least_squares(res,p,loss='soft_l1',max_nfev=30,ftol=1e-5)
    x0=fit.x[:n]
    print("edge",rg,chan,orient,"amp",norm,"width",round(fit.x[n],3),"position",np.round(np.polyfit(ys,x0+base,1),3),"mae",np.abs(fit.fun).mean().round(1),flush=True)
for c in range(3):
    for rg in [(169,187),(192,211),(213,232),(249,269),(272,289)]:
        rod(a,rg,lambda y:71.5+(y-200)*.074,c)
# Across many short line segments, inspect isolated, narrow, strong transitions with flat plateaus.
def stats(a):
    t=R.to_t(a)[None]*255
    out=[]
    for x in [t,t.transpose(2,3)]:
        x=x[0]
        v=x.unfold(2,11,1)
        l=v[:,:,:,:3].mean(-1);r=v[:,:,:,-3:].mean(-1); amp=r-l
        dz=(v[:,:,:,1:]-v[:,:,:,:-1])/(amp[:,:,:,None]+1e-6)
        mask=(amp.abs()>40)&(dz[:,:,:,4:6].max(-1).values==dz.max(-1).values)&(v[:,:,:,:3].std(-1)<.045*amp.abs())&(v[:,:,:,-3:].std(-1)<.045*amp.abs())&(dz[:,:,:,2:8].min(-1).values>-.13)
        if mask.sum()>0:
            d=dz[mask]
            out.append([len(d),*(torch.quantile(d.max(-1).values,torch.tensor([.3,.5,.8,.9,.98],device='cuda')).tolist()),float(d.min(-1).values.median())])
        else: out.append([0]*7)
    return np.array(out)
print('isolated edges target',stats(a))
def spectral(a):
    t=R.to_t(a)
    n=32
    v=(t[1]).unfold(0,n,n//2).unfold(1,n,n//2).contiguous().view(-1,n,n)
    hann=torch.hann_window(n,device='cuda'); v=(v-v.mean((1,2),keepdim=True))*hann[:,None]*hann[None,:]
    p=torch.fft.fft2(v).abs().square()
    f=torch.fft.fftfreq(n,device='cuda').abs();x,y=torch.meshgrid(f,f,indexing='ij')
    b=[]
    for hi in [0.16,0.25,.34,.43,.52]:
        for lo in [0,.2,.36]:
            if hi<=lo:continue
            mask=(x.maximum(y)<hi)&(x.maximum(y)>=hi-.09)&(x.minimum(y)>=lo)&(x.minimum(y)<lo+.12)
            if mask.any(): b.append(p[:,mask].mean(1))
    bands=torch.stack(b,1)
    sel=bands[:,0]>bands[:,0].median()
    return torch.quantile((bands[sel]+1e-12).log10()-(bands[sel,0:1]+1e-12).log10(),.5,dim=0).cpu().numpy()
print('spectrum target',spectral(a))
hs=R.fit_hr(18)
for mode,s in [('bicubic',0),('area',0),('bilinear',0),('bicubic',1.),('bicubic',1.6),('bicubic',2.),('bicubic',2.4),('area',1.5)]:
    all_stats=[];sp=[]
    for h in hs:
        t=R.to_t(h)[None]
        if s:
            g=torch.arange(-9,10,device='cuda')/s;g=(-.5*g*g).exp();g/=g.sum()
            t=F.conv2d(F.pad(t,(9,9,0,0),'reflect'),g.view(1,1,1,-1).expand(3,1,1,-1),groups=3)
            t=F.conv2d(F.pad(t,(0,0,9,9),'reflect'),g.view(1,1,-1,1).expand(3,1,-1,1),groups=3)
        v=F.interpolate(t,scale_factor=.25,mode=mode,**({} if mode=='area' else dict(antialias=True,align_corners=False)))
        lr=R.to_img(v[0]); all_stats.append(stats(lr).mean(0));sp.append(spectral(lr))
    print('MODEL',mode,s,'edges',np.median(all_stats,0).round(3),'range tail',np.quantile(np.array(all_stats)[:,-2],[.1,.9]),'spectrum',np.median(sp,0).round(3),flush=True)

