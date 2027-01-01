import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Approximate the source in RGB, with centered, antialiased 4x sampling."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rgb = torch.from_numpy(np.ascontiguousarray(hr)).to(device, torch.float32)
    rgb = rgb.permute(2, 0, 1).unsqueeze(0) / 255
    # Convolve at HR before centered subsampling using one separable kernel.
    u = torch.arange(-9, 11, device=device, dtype=rgb.dtype) - 0.5
    kernel = torch.exp(-0.5 * (u / 2.3).square())
    kernel = kernel / kernel.sum()
    rgb = F.pad(rgb, (8, 8, 8, 8), mode='replicate')
    rgb = F.conv2d(rgb, kernel.view(1, 1, 1, -1).expand(3, 1, 1, -1), stride=(1, 4), groups=3)
    rgb = F.conv2d(rgb, kernel.view(1, 1, -1, 1).expand(3, 1, -1, 1), stride=(4, 1), groups=3)
    a = rgb.clamp(1e-7, 1-1e-7)
    out = torch.sigmoid(1.8 * torch.logit(a) - 0.05)
    return (255 * out[0]).round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()


