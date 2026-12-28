import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _make_kernel(major_sigma, minor_sigma, degrees, resample):
    """Compose the optical blur and the centered x4 resampling footprint."""
    y, x = np.mgrid[-12:13, -12:13]
    angle = np.deg2rad(degrees)
    major = x*np.cos(angle) + y*np.sin(angle)
    minor = -x*np.sin(angle) + y*np.cos(angle)
    optical = np.exp(-.5*((major/major_sigma)**2 + (minor/minor_sigma)**2))
    optical /= optical.sum()
    radius = np.abs(np.arange(-7.5, 8.)/4.)
    if resample == 'area':
        taps = (radius < .5).astype(np.float64)
    elif resample == 'cubic':
        taps = np.where(radius <= 1., 1.5*radius**3 - 2.5*radius**2 + 1.,
                        -.5*radius**3 + 2.5*radius**2 - 4.*radius + 2.)
    else:
        raise ValueError(resample)
    taps /= taps.sum()
    kernel = cv2.filter2D(np.pad(np.outer(taps, taps), 12), -1, optical,
                          borderType=cv2.BORDER_CONSTANT)
    return (kernel/kernel.sum()).astype(np.float32)


KERNEL = _make_kernel(2.38, 1.2, 78., 'area')


def _apply(hr, kernel):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1).unsqueeze(1).float()
    weight = torch.tensor(kernel, dtype=x.dtype, device=device)[None, None]
    pad = (weight.shape[-1]-4)//2
    # Symmetric extension also handles an input smaller than the kernel.
    for dim in (2, 3):
        n = x.shape[dim]
        idx = torch.arange(-pad, n+pad, device=device) % (2*n)
        x = x.index_select(dim, torch.minimum(idx, 2*n-1-idx))
    out = F.conv2d(x, weight, stride=4)
    return out[:, 0].round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()


def degrade(hr):
    """Return uint8 source RGB with sample centers at HR position 1.5+4*j."""
    return _apply(hr, KERNEL)

