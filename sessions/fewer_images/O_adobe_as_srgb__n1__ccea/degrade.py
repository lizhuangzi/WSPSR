import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Fourfold downsampling with a centered Gaussian optical footprint."""
    # The even kernel is centered halfway between two input pixels.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device, torch.float32)
    x = x.permute(2, 0, 1)[None]
    pos = torch.arange(20, device=device, dtype=torch.float32) - 9.5
    g = torch.exp(-0.5 * (pos / 2.4).square())
    g = g / g.sum()
    # Symmetric reflection also handles the minimum (8 by 8) input size.
    h, w = hr.shape[:2]
    iy = torch.arange(-8, h + 8, device=device).remainder(2 * h)
    ix = torch.arange(-8, w + 8, device=device).remainder(2 * w)
    iy = torch.minimum(iy, 2 * h - 1 - iy)
    ix = torch.minimum(ix, 2 * w - 1 - ix)
    x = x.index_select(3, ix)
    x = F.conv2d(x, g.view(1, 1, 1, -1).expand(3, 1, 1, -1), stride=(1, 4), groups=3)
    x = x.index_select(2, iy)
    x = F.conv2d(x, g.view(1, 1, -1, 1).expand(3, 1, -1, 1), stride=(4, 1), groups=3)
    return x[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()

