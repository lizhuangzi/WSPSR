import numpy as np, torch, torch.nn.functional as F
import resolve as R
from degrade import degrade

# Compare direction-resolved spectra and their dependence on local orientation.
def features(im):
    x=R.to_t(im)
    y=(x*x.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
    n=64
    p=y.unfold(0,n,32).unfold(1,n,32).reshape(-1,n,n)
    win=torch.hann_window(n,device='cuda')
    s=torch.fft.fft2((p-p.mean((1,2),keepdim=True))*win[:,None]*win[None,:]).abs().square()
    f=torch.fft.fftfreq(n,device='cuda')
    y,x=torch.meshgrid(f,f,indexing='ij')
    r=(x*x+y*y).sqrt()
    ang=torch.atan2(y,x)
    def energy(lo,hi,k=0):
        if k==0: return s[:,(r>=lo)&(r<hi)].mean(1).clamp_min(1e-9).log10()
        m=(r>=lo)&(r<hi)
        return (s[:,m]*torch.exp(1j*k*ang[m])).sum(1)/s[:,m].sum(1).clamp_min(1e-9)
    low=energy(.07,.145)
    # Match by texture strength, low-frequency slope, and orientation before comparing fine frequencies.
    orient=energy(.06,.18,2)
    mid=energy(.145,.23)
    desc=torch.stack([low,mid-low,orient.real,orient.imag,energy(.06,.18,4).real],1)
    masks=[]
    for deg in range(0,180,15):
        angle=(torch.remainder(ang*180/np.pi-deg+90,180)-90).abs()<9
        masks.extend([angle&(r>=q)&(r<q+.08) for q in [.08,.18,.27,.36,.44,.52,.60]])
    ms=torch.stack(masks).float().flatten(1)
    z=(s.flatten(1)@ms.T/ms.sum(1).clamp_min(1)).clamp_min(1e-9).log10().reshape(-1,12,7)
    return desc,(z-z[:,:,:1]).flatten(1)
def generate(hr,a,b,angle,strength=0):
    # Centered Gaussian pixel integration, optionally adding positive box aperture.
    axis=torch.arange(-12,16,device='cuda')-1.5
    y,x=torch.meshgrid(axis,axis,indexing='ij')
    t=np.deg2rad(angle)
    k=torch.exp(-.5*(((x*np.cos(t)+y*np.sin(t))/b)**2+((-x*np.sin(t)+y*np.cos(t))/a)**2))
    rgb=R.to_t(hr)[:,None]
    v=F.conv2d(F.pad(rgb,(12,12,12,12),mode='reflect'),(k/k.sum())[None,None],stride=4)
    return R.to_img(v[:,0])
def aggregate(actual, sims):
    # Nonparametric adjustment for cross-scene content using coarse statistics.
    d,z=[torch.cat(v) for v in zip(*sims)]
    scale=d.std(0).clamp_min(.03)
    preds=[]
    for a,b in actual:
        keep=(a[:,0]>-.65)
        if not keep.any():continue
        a,b=a[keep],b[keep]
        dist=torch.cdist(a/scale,d/scale)
        idx=dist.topk(32,largest=False).indices
        diff=b-z[idx].mean(1)
        preds.append(diff.median(0).values)
    e=torch.stack(preds).mean(0).reshape(12,7)
    return e
ts=list(map(features,R.targets()))
hs=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for i,h in enumerate(R.fit_hr()) if i%4!=3]
for name,fn in [('cubic',R.bicubic),('degrade.py',degrade),('g1',lambda im:generate(im,1.5,2.5,77)),('g2',lambda im:generate(im,1.55,2.65,78)),('g3',lambda im:generate(im,1.45,2.60,77)),('g4',lambda im:generate(im,1.6,2.7,79))]:
    sims=[features(fn(im)) for im in hs]
    e=aggregate(ts,sims).cpu().numpy()
    print(name,'errors',np.round(e[:,1:5],2).tolist(),'midband rms',np.round((e[:,2:5]**2).mean()**.5,4),'diag corner',e[[3,9],-2:].round(2).tolist(),flush=True)

