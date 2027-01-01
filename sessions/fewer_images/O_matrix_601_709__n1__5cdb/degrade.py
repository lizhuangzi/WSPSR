import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Estimate source RGB samples on the centered x4 grid, in encoded intensity."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1).float()
    u = torch.arange(24, device=device, dtype=torch.float32) - 11.5
    yy, xx = torch.meshgrid(u, u, indexing='ij')

    def gaussian(x, y, sx, sy, rho):
        radius = ((x/sx)**2 - 2*rho*x*y/(sx*sy) + (y/sy)**2) / (1-rho*rho)
        values = torch.exp(-.5*radius)
        return values / values.sum()

    def cubic(v):
        a = (v / 4).abs()
        return torch.where(a <= 1, 1.5*a**3 - 2.5*a**2 + 1,
                           torch.where(a < 2, -.5*a**3 + 2.5*a**2 - 4*a + 2, 0.))

    direct = gaussian(xx, yy, 1.76, 2.61, .19)
    v = torch.arange(-8, 9, device=device, dtype=torch.float32)
    vy, vx = torch.meshgrid(v, v, indexing='ij')
    optical = gaussian(vx, vy, 1.03, 2.17, .395)
    base = cubic(xx) * cubic(yy)
    filtered = F.conv2d(base[None, None], optical[None, None], padding=8)[0, 0]
    # Similar measured attenuation can arise with or without cubic side lobes.
    kernel = .5*direct + .5*filtered/filtered.sum()
    x = F.pad(x[:, None], (10, 10, 10, 10), mode='replicate')
    out = F.conv2d(x, kernel[None, None], stride=4)
    return out[:, 0].round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()

