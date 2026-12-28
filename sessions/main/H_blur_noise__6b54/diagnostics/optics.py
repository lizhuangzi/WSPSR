import resolve as R
import torch
import numpy as np
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=200)
def stat(a):
    x=R.to_t(a)*255
    h,w=x.shape[1:]
    x=x.unfold(1,96,64).unfold(2,96,64).reshape(3,-1,96,96)
    hw=torch.hann_window(96,device='cuda')
    f=torch.fft.fft2((x-x.mean((-1,-2),keepdim=True))*hw[:,None]*hw)
    # Cross spectrum avoids the bias of independent noise.
    p=((f[0]+f[2])*f[1].conj()).mean(0)
    fy=torch.fft.fftfreq(96,device='cuda')[:,None]
    fx=fy.T
    r=(fx**2+fy**2)**.5
    masks=[(r>=lo)&(r<lo+.05) for lo in np.arange(.025,.66,.05)]
    band=torch.stack([p.real[m].mean() for m in masks])
    # phase slope of the RGB channel pairs
    shifts=[]
    for j in [0,2]:
        c=(f[j]*f[1].conj()).mean(0)
        for u,v in [(fx,fy),(fy,fx)]:
            m=(u>.12)&(u<.28)&(v.abs()<.10)
            shifts.append(float(c[m].sum().angle()/(-2*torch.pi*.18)))
    return (band/band[1]).clamp_min(1e-8).cpu().numpy(),shifts
def blur(x,s):
    if s==0:return x
    u=torch.arange(-12,13,device='cuda')
    k=torch.exp(-.5*(u/s)**2);k/=k.sum()
    return F.conv2d(F.conv2d(F.pad(x,(12,12,12,12),mode='reflect'),k.view(1,1,1,-1).expand(3,1,1,25),groups=3),k.view(1,1,-1,1).expand(3,1,25,1),groups=3)
def summarize(imgs):
    s,shift=zip(*[stat(a) for a in imgs])
    return np.median(np.array(s),axis=0),np.median(shift,0)
T,shift=summarize(R.targets())
print('target power',np.log10(T),'shift',shift)
H=R.fit_hr(36)
for typ,s in [('bic',0),('bic',1.5),('bic',2),('bic',2.5),('bic',3),('box',0),('lin',2),('lin',2.5),('lin',3)]:
    imgs=[]
    for a in H:
        x=blur(R.to_t(a)[None],s)
        if typ=='box': y=F.avg_pool2d(x,4)
        else: y=F.interpolate(x,scale_factor=.25,mode='bicubic' if typ=='bic' else 'bilinear',align_corners=False,antialias=typ=='bic')
        imgs.append(R.to_img(y[0]))
    b,sh=summarize(imgs)
    print(typ,s,'power difference (model - target)',np.log10(b/T))
