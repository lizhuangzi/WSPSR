import sys
sys.path.insert(0,'work')
from degrade import degrade
import numpy as np, torch, cv2, resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=170)
def metrics(a):
    x=R.to_t(a);y=(.299*x[0]+.587*x[1]+.114*x[2])*255
    n=48
    p=y.unfold(0,n,12).unfold(1,n,12).reshape(-1,n,n)
    w=torch.hann_window(n,device='cuda');w=w[:,None]*w[None,:]
    z=torch.fft.fft2((p-(p*w).sum((1,2))[:,None,None]/w.sum())*w).abs().square()
    fy,fx=torch.meshgrid(torch.fft.fftfreq(n,device='cuda'),torch.fft.fftfreq(n,device='cuda'),indexing='ij')
    r=(fy.square()+fx.square()).sqrt()
    # Estimate orientation and concentration from independent lower frequencies.
    band=(r>.09)&(r<.30)
    angle=torch.atan2(fy,fx)
    a=(z[:,band]*torch.polar(torch.ones_like(angle[band]),2*angle[band])*r[band]).sum(1)
    strength=a.abs()/((r[band]*z[:,band]).sum(1)+1e-8);th=a.angle()/2
    energy=z[:,band].mean(1)
    slopes=torch.minimum(th.sin().abs(),th.cos().abs())/torch.maximum(th.sin().abs(),th.cos().abs())
    pick=(strength>.79)&(slopes>.17)&(slopes<.85)&(energy>energy.quantile(.35))
    z=z[pick];th=th[pick]
    if not len(th):return np.zeros(8)+np.nan
    # Steer along the estimated Fourier ridge. Sample both its continuation
    # beyond the axial Nyquist and its mirror across the dominant axis.
    u=th.cos();v=th.sin();scale=torch.maximum(u.abs(),v.abs());u=u/scale;v=v/scale
    def sample(f,mirror=False):
        vals=[]
        for off in [-.016,0,.016]:
            xx=(f*u-off*v);yy=(f*v+off*u)
            if mirror: yy=-yy
            xx=(xx*n).round().long()%n;yy=(yy*n).round().long()%n
            vals.append(z[torch.arange(len(z),device='cuda'),yy,xx])
        return torch.stack(vals).mean(0)
    ref=sample(.34)
    out=[]
    for f in [.41,.46,.54,.59,.64]:
        out.append(float(((sample(f)+1)/(ref+1)).log10().median()))
    for f in [.54,.59,.64]:
        out.append(float(((sample(f)+1)/(sample(f,True)+1)).log10().median()))
    return np.array(out)
hr=R.fit_hr(36)
sets=[('t',R.targets()),('current',[degrade(h) for h in hr]),('bic',[R.bicubic(h) for h in hr])]
for s in [2.1,2.35,2.55]:
    sets.append(('gauss'+str(s),[cv2.resize(cv2.GaussianBlur(h,(0,0),s),None,fx=.25,fy=.25,interpolation=cv2.INTER_CUBIC) for h in hr]))
for s in [.55,.62]:
    sets.append(('post'+str(s),[cv2.GaussianBlur(b,(0,0),s) for b in sets[2][1]]))
for name,ims in sets:
    z=np.stack([metrics(a) for a in ims])
    print(name,'mean',np.nanmean(z,0),'se',np.nanstd(z,0)/(len(z)**.5),flush=True)
    if name=='t':print(z,flush=True)

