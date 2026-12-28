import numpy as np
import torch
import torch.nn.functional as F


def _footprint(device):
    t = torch.arange(-9, 10, dtype=torch.float64, device=device)
    yy, xx = torch.meshgrid(t, t, indexing="ij")

    def spot(x, y):
        values = torch.exp(-((xx-x).square() + (yy-y).square()) / (2*.97**2))
        return values / values.sum()

    x0, y0 = -.85, .25
    k = .708 * spot(x0, y0) + .292 * spot(x0+4.57, y0+3.72)
    return k.float()[None,None]


def degrade(hr):
    """Sample a two-lobed optical footprint on the x4 lattice (RGB, 8-bit)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image = torch.from_numpy(np.ascontiguousarray(hr)).to(device=device, dtype=torch.float32)
    image = image.permute(2, 0, 1).unsqueeze(1)
    # Periodic reflection indices also cover the smallest valid HR size (8).
    def reflected(n):
        pos = torch.arange(-9, n+9, device=device).remainder(2*(n-1))
        return torch.minimum(pos, 2*(n-1)-pos)
    image = image.index_select(2, reflected(hr.shape[0])).index_select(3, reflected(hr.shape[1]))
    lr = F.conv2d(image, _footprint(device), stride=4)
    return lr[:,0].round().clamp_(0,255).byte().permute(1,2,0).contiguous().cpu().numpy()


