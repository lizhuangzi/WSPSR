"""Source-camera forward model in RGB code values."""
import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Reduce an H x W x 3 uint8 RGB image to H/4 x W/4."""
    if hr.dtype != np.uint8 or hr.ndim != 3 or hr.shape[2] != 3:
        raise ValueError("expected uint8 H x W x 3 RGB")
    if any(n < 8 or n % 8 for n in hr.shape[:2]):
        raise ValueError("height and width must be positive multiples of eight")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.as_tensor(np.ascontiguousarray(hr), device=device).permute(2, 0, 1)[None].float() / 255
    # Centered cubic reduction, convolved with a Gaussian on the HR grid.
    pos = (torch.arange(16, device=device) - 7.5).abs() / 4
    cubic = torch.where(pos < 1, 1.5 * pos**3 - 2.5 * pos**2 + 1,
                        -.5 * pos**3 + 2.5 * pos**2 - 4 * pos + 2)
    sigma = 2.05
    offset = torch.arange(-9, 10, device=device)
    gaussian = torch.exp(-.5 * (offset / sigma).square())
    kernel = F.conv1d(cubic[None, None], gaussian[None, None], padding=18).flatten()
    kernel /= kernel.sum()
    pad = (len(kernel) - 4) // 2
    for axis in (3, 2):
        n = x.shape[axis]
        # Symmetric extension includes the endpoint and also covers tiny inputs.
        idx = torch.arange(-pad, n + pad, device=device) % (2 * n)
        x = x.index_select(axis, torch.minimum(idx, 2 * n - 1 - idx))
        if axis == 3:
            filt, stride = kernel.view(1, 1, 1, -1), (1, 4)
        else:
            filt, stride = kernel.view(1, 1, -1, 1), (4, 1)
        x = F.conv2d(x, filt.expand(3, 1, *filt.shape[2:]), stride=stride, groups=3)
    x = x.clamp(0, 1)
    x = x.square() * (3 - 2 * x)
    return (x[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()


