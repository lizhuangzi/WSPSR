import numpy as np
import torch
import torch.nn.functional as F


def _observe(x, sigma=1.8):
    """Noiseless LR mean. Input and output are NCHW, in 8-bit units."""
    r = int(np.ceil(3 * sigma))
    offsets = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    kernel = torch.softmax(-0.5 * (offsets / sigma).square(), dim=0)
    for horizontal in (True, False):
        shape = (1, 1, 1, -1) if horizontal else (1, 1, -1, 1)
        pad = (r, r, 0, 0) if horizontal else (0, 0, r, r)
        weight = kernel.reshape(shape).expand(3, -1, -1, -1)
        x = F.conv2d(F.pad(x, pad, mode="replicate"), weight, groups=3)
    return F.interpolate(x, scale_factor=0.25, mode="bicubic",
                         align_corners=False, antialias=True)


def _sample(hr, sigma):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1)
    mean = _observe(x[None].float(), sigma)
    middle = hr[hr.shape[0] // 2, hr.shape[1] // 2].astype(np.int64)
    seed = int(middle @ np.array([1, 257, 65537]))
    gen = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(mean.shape, device=device, generator=gen)
    return (mean + 7.0 * noise)[0].round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()


def degrade(hr):
    """Return a seeded realization of the fitted x4 RGB observation model."""
    return _sample(hr, 1.8)

