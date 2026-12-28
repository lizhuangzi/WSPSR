import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Apply an elliptical prefilter and sample one RGB value per 4x4 cell."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device, torch.float32)
    x = x.permute(2, 0, 1)[None]
    # The stride-four convolution samples the first cell at HR coordinate 1.5 + offset.
    offset = 0.0
    u = torch.arange(16, device=device) - (7.5 + offset)
    y, x_coord = torch.meshgrid(u, u, indexing="ij")
    sigma_x, sigma_y, rho = 1.94, 1.55, 0.30
    nx, ny = x_coord / sigma_x, y / sigma_y
    q = (nx.square() + ny.square() - 2 * rho * nx * ny) / (1 - rho * rho)
    weights = torch.exp(-0.5 * q)
    weights = (weights / weights.sum()).expand(3, 1, 16, 16).contiguous()
    x = F.pad(x, (6, 6, 6, 6), mode="reflect")
    lr = F.conv2d(x, weights, stride=4, groups=3)
    return lr[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()

