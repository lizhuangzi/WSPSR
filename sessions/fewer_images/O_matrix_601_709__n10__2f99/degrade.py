import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Integrate RGB with an elliptical Gaussian at the centers of the 4x4 cells."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    axis = torch.arange(28, dtype=torch.float64, device=device) - 13.5
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    angle = np.deg2rad(76.0)
    major = np.cos(angle) * x + np.sin(angle) * y
    minor = -np.sin(angle) * x + np.cos(angle) * y
    kernel = torch.exp(-0.5 * ((major / 2.54)**2 + (minor / 1.51)**2))
    kernel = (kernel / kernel.sum()).float()[None, None]
    rgb = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1)[:, None].float()
    # Reflect at the centers of the two outermost HR pixels, including on tiny inputs.
    for dim in (2, 3):
        size = rgb.shape[dim]
        idx = torch.arange(-12, size + 12, device=device) % (2 * size - 2)
        rgb = rgb.index_select(dim, torch.minimum(idx, 2 * size - 2 - idx))
    lr = F.conv2d(rgb, kernel, stride=4)
    return lr[:, 0].round().clamp_(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
