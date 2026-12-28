import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Apply the fitted tilted optical blur and integrate each 4 by 4 pixel."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # Merge the optical kernel and pixel integration before decimation.
    z = torch.arange(-6, 7, device=dev, dtype=torch.float32)
    y, x = torch.meshgrid(z, z, indexing="ij")
    angle = np.deg2rad(20.0)
    major = x * np.cos(angle) + y * np.sin(angle)
    minor = y * np.cos(angle) - x * np.sin(angle)
    k = torch.exp(-0.5 * ((major / 1.56) ** 2 + (minor / 0.60) ** 2))
    k = k / k.sum()
    kernel = F.conv2d(F.pad(k[None,None], (3,3,3,3)), torch.ones(1,1,4,4,device=dev)) / 16
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(dev).permute(2,0,1).float()[:,None]
    mode = "reflect" if min(hr.shape[:2]) > 6 else "replicate"
    result = F.conv2d(F.pad(x, (6,6,6,6),mode=mode), kernel,stride=4)
    return result[:,0].round().clamp(0,255).byte().permute(1,2,0).cpu().numpy()

