import numpy as np
import torch
import torch.nn.functional as F

GAINS = (233 / 255, 1.0, 1.10)
POWER = 1.26


def degrade(hr):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.as_tensor(np.ascontiguousarray(hr), device=device).permute(2, 0, 1)[None].float()
    # Symmetric extension matches the half-pixel centers of the antialiased cubic.
    x = torch.cat((x[:, :, :8].flip([2]), x, x[:, :, -8:].flip([2])), 2)
    x = torch.cat((x[:, :, :, :8].flip([3]), x, x[:, :, :, -8:].flip([3])), 3)
    x = F.interpolate(x, scale_factor=.25, mode='bicubic', align_corners=False, antialias=True)
    x = x[0, :, 2:-2, 2:-2].clamp(0, 255).div(255).pow(POWER)
    x = x * x.new_tensor(GAINS)[:, None, None]
    return (x.clamp(0, 1)*255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()

