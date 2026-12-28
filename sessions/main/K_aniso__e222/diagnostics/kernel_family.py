import torch
import numpy as np
import torch.nn.functional as F

def degrade(hr):
    """Centered x4 sampling with a separable reconstruction kernel."""
    device="cuda" if torch.cuda.is_available() else "cpu"
    x=torch.from_numpy(np.ascontiguousarray(hr)).to(device=device,dtype=torch.float32).permute(2,0,1)[None]
    t=torch.arange(16,device=device,dtype=x.dtype)-7.5
    u=t.abs()/4
    cub=torch.where(u<1,1+1.5*u**3-2.5*u*u,-.5*u**3+2.5*u*u-4*u+2)
    cub=cub/cub.sum()
    def kernel(sigma,mix):
        g=torch.exp(-.5*(t/sigma)**2)
        return (1-mix)*cub + mix*g/g.sum()
    kx=kernel(1.65,1.0)
    ky=kernel(1.3,1.0)
    # Half-sample reflection, including the boundary pixel.
    def indices(size):
        k=torch.arange(-6,size+6,device=device).remainder(2*size)
        return torch.minimum(k,2*size-1-k)
    xx=x.index_select(3,indices(x.shape[3]))
    z=F.conv2d(xx,kx.reshape(1,1,1,16).expand(3,1,1,16),stride=(1,4),groups=3)
    z=z.index_select(2,indices(z.shape[2]))
    z=F.conv2d(z,ky.reshape(1,1,16,1).expand(3,1,16,1),stride=(4,1),groups=3)
    return z[0].round().clamp(0,255).permute(1,2,0).byte().cpu().numpy()

