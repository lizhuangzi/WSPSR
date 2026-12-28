import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Centred, optically softened x4 sampling with radial light falloff."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.as_tensor(np.ascontiguousarray(hr), device=device).permute(2, 0, 1)[None].float()
    # Fold a symmetric Gaussian optical PSF into the antialiased cubic kernel.
    t = torch.arange(-7.5, 8, device=device) / 4
    a = t.abs()
    cubic = torch.where(a <= 1, 1.5*a**3 - 2.5*a**2 + 1,
                        -0.5*a**3 + 2.5*a**2 - 4*a + 2)
    offsets = torch.arange(-5, 6, device=device)
    psf = (-0.5*(offsets/1.20)**2).exp()
    k = F.conv1d(cubic[None, None], psf[None, None], padding=10).flatten()
    k = k / k.sum()

    # Mirror about the ends of pixels, including the endpoint itself.
    def symmetric_idx(n, pad):
        i = torch.arange(-pad, n + pad, device=device).remainder(2*n)
        return torch.minimum(i, 2*n - 1 - i)

    pad = (len(k) - 4)//2
    x = F.conv2d(x.index_select(3, symmetric_idx(x.shape[3], pad)),
                 k.view(1,1,1,-1).expand(3,1,1,-1), stride=(1,4), groups=3)
    x = F.conv2d(x.index_select(2, symmetric_idx(x.shape[2], pad)),
                 k.view(1,1,-1,1).expand(3,1,-1,1), stride=(4,1), groups=3)
    h,w = x.shape[-2:]
    dx = torch.arange(w, device=device) - (w-1)*0.5
    dy = torch.arange(h, device=device) - (h-1)*0.5
    r2 = (dx[None,:].square() + dy[:,None].square())/(0.25*(h*h+w*w))
    gain = 1 - 0.23*r2.pow(1.10)
    return (x.clamp(0,255)*gain).round().byte()[0].permute(1,2,0).contiguous().cpu().numpy()
