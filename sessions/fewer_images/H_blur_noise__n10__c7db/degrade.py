import numpy as np
import torch
import torch.nn.functional as F


def _source_mean(hr):
    """Expected LR signal in 8-bit code levels, before sensor noise."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device)
    x = x.permute(2, 0, 1).unsqueeze(0).float()
    return _project(x)


def _project(x):
    """Apply the spatial response to a batch of floating-point RGB tensors."""
    t = torch.arange(-6, 7, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (t / 1.5).square())
    kernel = kernel / kernel.sum()
    for vertical in (False, True):
        size = (-1, 1) if vertical else (1, -1)
        pad = (0, 0, 6, 6) if vertical else (6, 6, 0, 0)
        weights = kernel.reshape(1, 1, *size).expand(3, 1, -1, -1)
        x = F.conv2d(F.pad(x, pad, mode='reflect'), weights, groups=3)
    x = F.interpolate(x, scale_factor=0.25, mode='bicubic',
                      align_corners=False, antialias=True)
    return x


def degrade(hr):
    """Simulate the source and return a repeatable uint8 RGB observation."""
    x = _source_mean(hr)
    device = x.device
    seed = 271828 + int(hr[::8, ::8].sum(dtype=np.int64))
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(x.shape, generator=generator, device=device)
    return (x + 6.9 * noise).round().clamp(0, 255)[0].permute(1, 2, 0).byte().cpu().numpy()


