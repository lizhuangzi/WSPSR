"""Effective x4 source sampling kernel, estimated from 20 unpaired LR images."""
import numpy as np
import torch
import torch.nn.functional as F


def _kernel(device):
    # Coordinates for cross-correlation. Positive x points right, positive y down.
    grid = torch.arange(16, device=device, dtype=torch.float32) - 7.5
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    x = x + 0.85
    y = y + 0.45
    dx, dy = 4.76770544052124, 3.6626336574554443
    mix = 0.259886771440506

    def gaussian(x, y, sx, sy, corr):
        x, y = x / sx, y / sy
        w = torch.exp(-0.5 * (x.square() + y.square() - 2 * corr * x * y) / (1 - corr**2))
        return w / w.sum()

    main = gaussian(
        x + mix * dx, y + mix * dy,
        0.8817468881607056, 1.153526782989502, -0.04832400754094124,
    )
    echo = gaussian(
        x - (1 - mix) * dx, y - (1 - mix) * dy,
        0.4716126620769501, 0.41422685980796814, 0.4833391308784485,
    )
    return ((1 - mix) * main + mix * echo)[None, None]


def _sample(x, kernel):
    mode = "reflect" if min(x.shape[-2:]) > 6 else "replicate"
    padded = F.pad(x, (6, 6, 6, 6), mode=mode)
    return F.conv2d(padded, kernel.expand(3, 1, -1, -1), stride=4, groups=3)


def degrade(hr):
    """Return a uint8 RGB source-like observation of a uint8 RGB HR image."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1)[None].float()
    lr = _sample(x, _kernel(device)).round().clamp(0, 255).byte()
    return lr[0].permute(1, 2, 0).contiguous().cpu().numpy()

