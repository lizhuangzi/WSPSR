import numpy as np
import torch
import torch.nn.functional as F


def _project(rgb):
    """Continuous source observation on a normalized NCHW tensor."""
    h, w = rgb.shape[-2:]
    device = rgb.device
    v = torch.arange(16, dtype=torch.float32, device=device) - 7.5
    dy, dx = torch.meshgrid(v, v, indexing='ij')
    theta = np.deg2rad(22.)
    major = dx * np.cos(theta) + dy * np.sin(theta)
    minor = dy * np.cos(theta) - dx * np.sin(theta)
    k = torch.exp(-0.5 * ((major / 2.02) ** 2 + (minor / 1.35) ** 2))
    k = (k / k.sum()).reshape(1, 1, 16, 16)
    iy = torch.arange(-6, h + 6, device=device).remainder(2 * h)
    ix = torch.arange(-6, w + 6, device=device).remainder(2 * w)
    rgb = rgb.index_select(-2, torch.minimum(iy, 2*h-1-iy))
    rgb = rgb.index_select(-1, torch.minimum(ix, 2*w-1-ix))
    lr = F.conv2d(rgb.reshape(-1, 1, h+12, w+12), k, stride=4)
    return lr.reshape(-1, 3, h//4, w//4).clamp(0., 1.).pow(1.20)


def degrade(hr):
    """Return the x4 source observation of a uint8 RGB raster."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rgb = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1)
    lr = _project(rgb[None].float() / 255.)[0]
    return (lr * 255.).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()

