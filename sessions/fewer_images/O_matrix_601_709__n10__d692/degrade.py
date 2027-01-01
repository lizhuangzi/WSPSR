import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Centered x4 reduction, with a tilted elliptical prefilter, in RGB code space."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    axis = np.arange(-8, 9, dtype=np.float64)
    y, x = np.meshgrid(axis, axis, indexing="ij")
    angle = np.deg2rad(75.0)
    u = x * np.cos(angle) + y * np.sin(angle)
    v = y * np.cos(angle) - x * np.sin(angle)
    psf = np.exp(-0.5 * ((u / 2.1) ** 2 + (v / 0.75) ** 2))
    psf /= psf.sum()
    # Combine prefilter and the four-by-four pixel footprint in a single stencil.
    stencil = np.zeros((20, 20), dtype=np.float64)
    for row in range(4):
        for col in range(4):
            stencil[row:row + 17, col:col + 17] += psf / 16
    kernel = torch.as_tensor(stencil, dtype=torch.float32, device=device)[None, None]
    pixels = torch.from_numpy(np.ascontiguousarray(hr)).to(device, torch.float32)
    pixels = pixels.permute(2, 0, 1)[:, None]
    # Symmetric extension also works when a side is only eight pixels.
    indices = []
    for length in hr.shape[:2]:
        i = torch.arange(-8, length + 8, device=device) % (2 * length)
        indices.append(torch.minimum(i, 2 * length - 1 - i))
    padded = pixels.index_select(2, indices[0]).index_select(3, indices[1])
    lr = F.conv2d(padded, kernel, stride=4)[:, 0].permute(1, 2, 0)
    return lr.round().clamp(0, 255).to(torch.uint8).contiguous().cpu().numpy()

