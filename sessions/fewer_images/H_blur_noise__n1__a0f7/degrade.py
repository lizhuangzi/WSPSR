import numpy as np
import torch
import torch.nn.functional as F


def _reduce(hr, sigma):
    """Gaussian prefilter and centered antialiased cubic x4 reduction."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device, torch.float32)
    x = x.permute(2, 0, 1)[None]
    if sigma:
        # Gaussian optical blur on the HR grid, with a symmetric boundary.
        r = int(np.ceil(3.5 * sigma))
        t = torch.arange(-r, r + 1, device=device)
        g = torch.exp(-0.5 * (t / sigma).square())
        g = g / g.sum()
        for axis in (3, 2):
            n = x.shape[axis]
            i = torch.arange(-r, n + r, device=device) % (2*n)
            x = x.index_select(axis, torch.minimum(i, 2*n - 1 - i))
            shape = (1, 2*r+1) if axis == 3 else (2*r+1, 1)
            x = F.conv2d(x, g.reshape(1, 1, *shape).expand(3, 1, *shape).contiguous(), groups=3)
    # Sample the Keys kernel at the 16 HR pixel centers for an LR pixel.
    t = (torch.arange(16, device=device) - 7.5).abs() / 4
    k = torch.where(t < 1, 1.5*t**3 - 2.5*t**2 + 1,
                    -0.5*t**3 + 2.5*t**2 - 4*t + 2)
    k = k / k.sum()
    # Symmetric extension includes the boundary pixel (as in R.bicubic).
    for axis in (3, 2):
        n = x.shape[axis]
        i = torch.arange(-6, n + 6, device=device) % (2*n)
        x = x.index_select(axis, torch.minimum(i, 2*n - 1 - i))
        shape, stride = ((1, 16), (1, 4)) if axis == 3 else ((16, 1), (4, 1))
        x = F.conv2d(x, k.reshape(1, 1, *shape).expand(3, 1, *shape).contiguous(),
                     stride=stride, groups=3)
    return x[0].permute(1, 2, 0).round().clamp(0, 255)


def _observed(hr, sigma, noise_sd):
    lr = _reduce(hr, sigma)
    noise = torch.randn(lr.shape, device=lr.device,
                        generator=torch.Generator(device=lr.device).manual_seed(37481))
    return (lr + noise_sd * noise).round().clamp(0, 255).to(torch.uint8).cpu().numpy()


def degrade(hr):
    """Estimated source LR from an 8-bit RGB HR image, at one quarter size."""
    return _observed(hr, 1.8, 6.9)
