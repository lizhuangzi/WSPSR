import numpy as np
import torch
import torch.nn.functional as F


SAMPLE_SCALES = (0.9886, 1.0, 1.0117)
BLUR_SIGMA = 0.51


def degrade(hr):
    """Simulate the centered x4 reduction and lateral chromatic aberration."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device=device, dtype=torch.float32)
    x = x.permute(2, 0, 1).unsqueeze(0)
    x = F.interpolate(x, scale_factor=0.25, mode='bicubic', align_corners=False, antialias=True)
    axis = torch.arange(-2, 3, device=device)
    kernel = torch.exp(-0.5 * (axis / BLUR_SIGMA).square())
    kernel = kernel / kernel.sum()
    filt = (kernel[:, None] * kernel[None, :]).expand(3, 1, 5, 5)
    x = F.conv2d(F.pad(x, (2, 2, 2, 2), mode='replicate'), filt, groups=3)
    h, w = x.shape[-2:]
    y = torch.arange(h, device=device) * (2 / (h - 1)) - 1
    u = torch.arange(w, device=device) * (2 / (w - 1)) - 1
    yy, xx = torch.meshgrid(y, u, indexing='ij')
    grid = torch.stack((xx, yy), dim=-1)
    scales = x.new_tensor(SAMPLE_SCALES).view(3, 1, 1, 1)
    rgb = F.grid_sample(x.transpose(0, 1), grid[None] * scales, mode='bilinear',
                        padding_mode='reflection', align_corners=True)
    return rgb[:, 0].round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()



