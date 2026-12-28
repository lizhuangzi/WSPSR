import numpy as np
import torch
import torch.nn.functional as F


def _project(x):
    device = x.device
    # Blur on the HR lattice, then sample the mean of the two central
    # pixels on each axis (bilinear sampling at the center of a 4x4 cell).
    u = torch.arange(-8, 9, device=device, dtype=torch.float32)
    g = torch.exp(-.5*(u/2.0)**2)
    g = g / g.sum()
    k = .5*(F.pad(g,(1,0)) + F.pad(g,(0,1)))
    pad = (len(k)-4)//2
    def sym(n):
        i = torch.arange(-pad,n+pad,device=device).remainder(2*n)
        return torch.minimum(i,2*n-1-i)
    x = x.index_select(3,sym(x.shape[3]))
    x = F.conv2d(x,k.view(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3)
    x = x.index_select(2,sym(x.shape[2]))
    return F.conv2d(x,k.view(1,1,-1,1).expand(3,1,-1,1),stride=(4,1),groups=3)


def _clean(hr):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.as_tensor(np.ascontiguousarray(hr), device=device).permute(2,0,1).float()[None]
    return _project(x)[0].clamp(0,255)


def _observe(clean, gen):
    noise = torch.randn(clean.shape, dtype=torch.float32, device=clean.device, generator=gen)
    return (clean.float() + 7*noise).round().clamp(0,255).byte()


def degrade(hr):
    clean = _clean(hr)
    # Fix the draw for a given input while varying the field across scenes.
    seed = int(np.asarray(hr[::64,::64],dtype=np.uint64).sum()) + 701
    gen = torch.Generator(device=clean.device).manual_seed(seed)
    return _observe(clean,gen).permute(1,2,0).contiguous().cpu().numpy()
