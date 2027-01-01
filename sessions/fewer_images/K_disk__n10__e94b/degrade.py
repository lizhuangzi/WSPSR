import numpy as np
import torch
import torch.nn.functional as F

# Convolution of the fitted aperture with the short optical blur.
_axis = np.arange(16, dtype=np.float64) - 7.5
_radius = np.hypot(_axis[:, None], _axis[None, :])
_aperture = np.clip(3.40 + .5 - _radius, 0., 1.)
_smooth = np.exp(-.5 * (np.arange(-2, 3) / .35)**2)
_smooth /= _smooth.sum()
KERNEL = _aperture / _aperture.sum()
for _axis_index in (0, 1):
    KERNEL = sum(w * np.roll(KERNEL, offset, _axis_index)
                 for offset, w in zip(range(-2, 3), _smooth))

def degrade(hr):
    """Map uint8 RGB to x4 LR, averaging in the supplied RGB encoding."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    k = torch.as_tensor(KERNEL, dtype=torch.float32, device=device)[None, None]
    x = torch.as_tensor(np.ascontiguousarray(hr), device=device).permute(2,0,1).float()[:,None]
    # Six pixels of reflection put the first sample at (1.5, 1.5) HR pixels.
    filtered = F.conv2d(F.pad(x,(6,6,6,6),mode="reflect"), k, stride=4)
    return filtered[:,0].round().clamp_(0,255).byte().permute(1,2,0).contiguous().cpu().numpy()

