import numpy as np,torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=180)
d='cuda'
def stats(a):
    v=R.to_t(a)
    u=v.unfold(1,64,32).unfold(2,64,32).reshape(3,-1,64,64)
    win=torch.hann_window(64,device=d)
    f=torch.fft.fft2((u-u.mean((-1,-2),keepdim=True))*win[:,None]*win)
    z=((f[0]*f[1].conj()+f[1]*f[2].conj())*.5).real.mean(0)
    r=torch.fft.fftfreq(64,device=d).abs()
    b=(r[:,None]**2+r**2)**.5
    axis=(torch.minimum(r[:,None],r)<.07)
    diag=(torch.abs(r[:,None]-r)<.08)
    def get(mask):return z[mask].mean().clamp_min(1e-15)
    return np.array([float(torch.log10(get((b>lo)&(b<hi)&m)/get((b>.14)&(b<.20)&m))) for m in [axis,diag] for lo,hi in [(.22,.28),(.32,.38),(.4,.46),(.46,.505),(.53,.58) if m is diag else (.485,.506)]])
def blur(x,s):
    k=torch.arange(-7,8,device=d); k=(-k.square()/(2*s*s)).exp();k=k/k.sum()
    return F.conv2d(F.pad(F.conv2d(F.pad(x,(7,7,0,0),'reflect'),k.view(1,1,1,-1).expand(3,1,1,-1),groups=3),(0,0,7,7),'reflect'),k.view(1,1,-1,1).expand(3,1,-1,1),groups=3)
t=R.targets(); tar=np.stack([stats(x) for x in t])
print('target',np.median(tar,0)); print('target individual',tar)
hrs=R.fit_hr(38)
for mode,s in [('pre',0),('pre',1.5),('post',.52),('post',.60),('dec',2.1),('dec',2.4),('area',1.7)]:
    res=[]
    for a in hrs:
        x=R.to_t(a)[None]
        if mode in ['pre','dec','area'] and s:x=blur(x,s)
        if mode=='area':x=F.avg_pool2d(x,4,4)
        else:x=F.interpolate(x,scale_factor=.25,mode='bicubic',align_corners=False,antialias=mode!='dec')
        if mode=='post':x=blur(x,s)
        res.append(stats(R.to_img((x+torch.randn_like(x)*6.9/255)[0])))
    m=np.median(res,0);print(mode,s,'residual',m-np.median(tar,0),flush=True)
for a in t:
    x=R.to_t(a)[None]*255
    mean=F.avg_pool2d(x,8,4)[0]
    std=(F.avg_pool2d(x.square(),8,4)[0]-mean.square()).clamp_min(.01).sqrt()
    print('flat highlights')
    for c in range(3):
        p=mean[c][std[c]<8.5]
        print(np.round(torch.quantile(p,torch.tensor([0,.01,.5,.9,.99,.999,1.],device=d)).cpu().numpy(),1),end=' ')
    print()
    q=(mean-mean.mean(0)).square().sum(0).sqrt()
    neutral=(q<10)&(std.amax(0)<10)
    if neutral.any():print('neutral brightest',mean[:,neutral].mean(0).max().item())
