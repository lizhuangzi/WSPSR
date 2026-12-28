from pathlib import Path
import sys
sys.path.insert(0,str(Path('work').resolve()))
import numpy as np
import torch
import torch.nn.functional as F


def _clean(hr):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.as_tensor(np.ascontiguousarray(hr), device=device).permute(2, 0, 1).float()[None]
    # Sampled, scale-adjusted Keys kernel centered on the 4x4 pixel cell.
    u = torch.arange(16, device=device, dtype=torch.float32).sub(7.5).abs().div(4)
    cubic = torch.where(u <= 1, 1.5*u**3 - 2.5*u**2 + 1,
                        -.5*u**3 + 2.5*u**2 - 4*u + 2)
    g = torch.arange(-6, 7, device=device).float()
    g = torch.exp(-.5*(g/1.5)**2)
    k = F.conv1d(cubic.view(1,1,-1),g.view(1,1,-1),padding=6*2).flatten()
    k = k / k.sum()
    pad = (len(k)-4)//2
    def sym(n):
        i = torch.arange(-pad,n+pad,device=device).remainder(2*n)
        return torch.minimum(i,2*n-1-i)
    x = x.index_select(3,sym(x.shape[3]))
    x = F.conv2d(x,k.view(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3)
    x = x.index_select(2,sym(x.shape[2]))
    return F.conv2d(x,k.view(1,1,-1,1).expand(3,1,-1,1),stride=(4,1),groups=3)[0].clamp(0,255)


def preliminary(hr):
    clean = _clean(hr)
    # Fix the draw for a given input while varying the field across scenes.
    seed = int(np.asarray(hr[::64,::64],dtype=np.uint64).sum()) + 701
    gen = torch.Generator(device=clean.device).manual_seed(seed)
    noise = torch.randn(clean.shape,device=clean.device,generator=gen)
    return (clean + 7*noise).round().clamp(0,255).byte().permute(1,2,0).contiguous().cpu().numpy()

exec(Path("work/optics.py").read_text().split("T,shift=summarize")[0])
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def edges(a):
    x=R.to_t(a)
    y=(x[0]*.299+x[1]*.587+x[2]*.114)[None,None]*255
    widths=[]
    for z in [y,y.transpose(2,3)]:
        strip=F.avg_pool2d(z,(5,1),1)[0,0,::3]
        p=strip.unfold(1,12,1)
        l=p[:,:,:3].mean(-1);r=p[:,:,-3:].mean(-1)
        c=(r-l).abs()
        p=(p-l[:,:,None])/(r-l)[:,:,None]
        good=(c>45)&(p[:,:,5]<.5)&(p[:,:,6]>=.5)
        good &= (p[:,:,:3].abs().amax(-1)<.09)&((p[:,:,-3:]-1).abs().amax(-1)<.09)
        good &= (p[:,:,1:]-p[:,:,:-1]).amin(-1)>-.095
        v=p[good]
        if not len(v): continue
        # Width between 10% and 90%, with linear subpixel crossing locations.
        def xat(t):
            idx=(v<t).sum(-1).clamp(1,11)[:,None]
            a=v.gather(1,idx-1);b=v.gather(1,idx)
            return idx-1+(t-a)/(b-a).clamp_min(.005)
        widths.append((xat(.9)-xat(.1)).flatten())
    return torch.cat(widths) if widths else torch.empty(0,device='cuda')
def desc(imgs):
    q=torch.tensor([.01,.05,.10,.25,.5,.75],device='cuda')
    w=torch.cat([edges(a) for a in imgs])
    return len(w),torch.quantile(w,q).cpu().numpy()
def color(imgs):
    for a in imgs:
        x=R.to_t(a)[None]*255
        x=F.avg_pool2d(x,5,3)[0]
        bright=x.amin(0)>180
        white=x.amin(0)>225
        neargray=(x.amax(0)-x.amin(0))<18
        vec=(x-x[1])
        print('rgb-g med',np.round([float(row[neargray].median()) for row in vec],1),'bright gray',np.round([float(row[neargray & bright].median()) for row in vec],1),'whitecap',x.amax((1,2)).cpu().numpy().round(1))

def angular(a):
    x = R.to_t(a)*255
    x = x.unfold(1,96,64).unfold(2,96,64).reshape(3,-1,96,96)
    w=torch.hann_window(96, device='cuda')
    f=torch.fft.fft2((x-x.mean((-1,-2),keepdim=True))*w[:,None]*w)
    p=((f[0]+f[2])*f[1].conj()).real.mean(0)
    v=torch.fft.fftfreq(96,device='cuda')[:,None];u=v.T
    r=(u**2+v**2).sqrt()
    ang=torch.atan2(v,u)
    out=[]
    for azi in np.arange(8)*torch.pi/8:
        m=torch.cos(2*(ang-azi))>.925
        spec=[p[m&(r>l)&(r<h)].mean() for l,h in [(0.065,.13),(.25,.35),(.35,.47)]]
        out.append([float(torch.log10((t/spec[0]).clamp_min(1e-6))) for t in spec[1:]])
    return out
T=R.targets();H=R.fit_hr(36)
models={'target':T,'model':[preliminary(h) for h in H]}
def plusnoise(x):
    return R.to_img((x+torch.randn_like(x)*7/255)[0])
models['triangle']=[plusnoise(F.interpolate(R.to_t(h)[None],scale_factor=.25,mode='bilinear',antialias=True,align_corners=False)) for h in H]
models['gaussian']=[plusnoise(F.interpolate(blur(R.to_t(h)[None],2),scale_factor=.25,mode='bilinear',align_corners=False)) for h in H]
models['plain noisy']=[plusnoise(R.to_t(R.bicubic(h))[None]) for h in H]
torch.manual_seed(901)
for k,imgs in models.items():
    print(k,'edge widths',desc(imgs),'angular medians',np.median([angular(a) for a in imgs],0).T,flush=True)
    spec,shift=summarize(imgs)
    print(k,'cross power',np.log10(spec),flush=True)
print("target color stats")
color(T)
print("generic (synthetic) color stats")
color(models['model'][:10])
R.compare(preliminary, n=30)

def flatnoise(imgs):
    stats=[]
    for a in imgs:
        x=R.to_t(a)*255
        b=x.unfold(1,12,12).unfold(2,12,12).reshape(3,-1,12,12)
        m=b.mean((2,3),keepdim=True)
        d=b-m
        # Use slow variation to select tiles, independently of the finest scales.
        lo=F.avg_pool2d(d.flatten(0,1)[:,None],4,4).reshape(3,-1,3,3).square().mean((0,2,3))
        valid=((m>24)&(m<231)).reshape(3,-1).all(0)
        if valid.sum()<25:continue
        keep=valid & (lo<torch.quantile(lo[valid],.08))
        d=d[:,keep]
        v=d.flatten(1)
        sigma=v.square().mean(-1).sqrt()
        stats.append(torch.cat([sigma,(v**4).mean(-1)/sigma**4,torch.corrcoef(v)[[0,1,0],[1,2,2]],(d[:,:,:,1:]*d[:,:,:,:-1]).mean((1,2,3))/sigma**2]).cpu().numpy())
    print("median flat noise SD/kurtosis/cross RGB correlation/neighbor correlation",np.median(stats,0))
flatnoise(T)
flatnoise(models['model'])
