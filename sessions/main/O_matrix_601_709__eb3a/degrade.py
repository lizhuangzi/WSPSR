import numpy as np
import torch
import torch.nn.functional as F


def _project(image):
    """Linear source model for batched floating-point RGB, in the input's units."""
    device = image.device
    radius = 8
    axis = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    angle = np.deg2rad(7.0)
    minor = x * np.cos(angle) - y * np.sin(angle)
    major = x * np.sin(angle) + y * np.cos(angle)
    optical = torch.exp(-0.5 * ((minor / 0.95).square() + (major / 2.15).square()))
    optical = optical / optical.sum()
    box = optical.new_full((1, 1, 4, 4), 1 / 16)
    kernel = F.conv2d(optical[None, None], box, padding=3).expand(3, 1, -1, -1)

    # Reflect at pixel centers. Explicit indices also support 8-pixel input sides.
    for dim in (2, 3):
        length = image.shape[dim]
        period = 2 * (length - 1)
        index = torch.arange(-radius, length + radius, device=device) % period
        image = image.index_select(dim, torch.minimum(index, period - index))
    return F.conv2d(image, kernel, stride=4, groups=3)


def degrade(hr):
    """Return a uint8 RGB source-model LR image from an HWC uint8 HR image."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image = torch.as_tensor(np.ascontiguousarray(hr), device=device).float()
    low = _project(image.permute(2, 0, 1)[None])
    return low[0].round().clamp_(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()

