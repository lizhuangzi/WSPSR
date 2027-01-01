"""Effective source pipeline, with interpolator coordinates in HR pixel units."""
import numpy as np
import torch
import torch.nn.functional as F


TONE_POWER = 1.32
MAJOR_SIGMA = 2.08
MINOR_SIGMA = 1.26
ANGLE = np.deg2rad(23.0)


def _sample(x):
    """Apply the continuous-valued pipeline to normalized NCHW RGB."""
    height, width = x.shape[-2:]
    offsets = torch.arange(-8, 12, device=x.device, dtype=x.dtype) - 1.5
    x_offset = offsets[None, :]
    y_offset = offsets[:, None]
    major = x_offset * np.cos(ANGLE) + y_offset * np.sin(ANGLE)
    minor = y_offset * np.cos(ANGLE) - x_offset * np.sin(ANGLE)
    kernel = torch.exp(-0.5 * ((major / MAJOR_SIGMA) ** 2 + (minor / MINOR_SIGMA) ** 2))
    kernel = (kernel / kernel.sum()).expand(3, 1, -1, -1).contiguous()

    def symmetric_indices(length):
        # This reflection also works when a side is as small as eight.
        index = torch.arange(-8, length + 8, device=x.device) % (2 * length)
        return torch.minimum(index, 2 * length - 1 - index)

    extended = x.index_select(2, symmetric_indices(height))
    extended = extended.index_select(3, symmetric_indices(width))
    sampled = F.conv2d(extended, kernel, stride=4, groups=3)
    return sampled.clamp(0, 1).pow(TONE_POWER)


def degrade(hr):
    """Map an HWC uint8 RGB image to its deterministic quarter-size observation."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device, torch.float32)
    sampled = _sample(x.permute(2, 0, 1).unsqueeze(0) / 255)
    return (sampled[0] * 255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()

