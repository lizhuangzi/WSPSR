import resolve as R
from pilot_model import degrade
import torch
import numpy as np
from torch.nn.functional import avg_pool2d
np.set_printoptions(precision=3,linewidth=160,suppress=True)
def analyze(im):
    r,g,b=R.to_t(im)
    y=(.299*r+.587*g+.114*b)*255
    # Directional power across rectangular image, normalized over local tiles.
    p=112
    tiles=y.unfold(0,p,p//2).unfold(1,p,p//2).reshape(-1,p,p)
    w=torch.hann_window(p,device='cuda')
    pow=(torch.fft.fft2((tiles-tiles.mean((1,2),keepdim=True))*w[:,None]*w[None,:]).abs().square()+1e-8)
    fy,fx=torch.meshgrid(torch.fft.fftfreq(p,device='cuda'),torch.fft.fftfreq(p,device='cuda'),indexing='ij')
    rad=(fy**2+fx**2).sqrt()
    angle=(torch.atan2(fy,fx)/torch.pi*180)%180
    out=[]
    for k in range(8):
        mask=((angle-22.5*k+90)%180-90).abs()<11.25
        power=[]
        for lo,hi in [(.04,.105),(.105,.18),(.18,.27),(.27,.36),(.36,.45),(.45,.5)]:
            power.append(pow[:,mask&(rad>=lo)&(rad<hi)].mean(1).log10().median())
        out.append(torch.stack(power))
    # quantile of gradient blur width proxy: second and first difference energy on strong edges per orientation.
    return torch.stack(out).cpu().numpy()
for name,ims in [('source',R.targets()),('jpeg',[degrade(a[:a.shape[0]//8*8,:a.shape[1]//8*8]) for a in R.fit_hr(38)])]:
    p=np.stack([analyze(a) for a in ims])
    p-=p[:,:,:1].copy()
    if name=='source': s=p
    else:
        diff=s.mean(0)-p.mean(0)
        print('source minus jpeg log power',diff)
        for period in [2,4]:
            angles=np.arange(8)*np.pi/8
            for f in [np.cos,np.sin]:
                weight=f(period*angles)[None,:,None]
                a=(s*weight).mean(1);b=(p*weight).mean(1)
                print(period,f.__name__,'difference',np.round(a.mean(0)-b.mean(0),3),'SE',np.round(np.sqrt(a.var(0)/len(a)+b.var(0)/len(b)),3),'per target high',a[:,-2])
        a,b=s.mean(1),p.mean(1)
        print('isotropic',a.mean(0)-b.mean(0),'SE',np.sqrt(a.var(0)/len(a)+b.var(0)/len(b)))
