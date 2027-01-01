"""Effective RGB sampling model estimated from ten unpaired source observations."""
import numpy as np
import torch
import torch.nn.functional as F


def _make_kernel(spots):
    axis = np.arange(-7, 8, dtype=np.float64)
    y, x = np.meshgrid(axis, axis, indexing="ij")
    kernel = np.zeros_like(x)
    for mass, cx, cy, sx, sy, rho in spots:
        u, v = (x - cx) / sx, (y - cy) / sy
        spot = np.exp(-0.5 * (u**2 + v**2 - 2*rho*u*v) / (1-rho**2))
        kernel += mass * spot / spot.sum()
    return kernel.astype(np.float32)


# HR column and row offsets are relative to the upper-left pixel of each 4x4 cell.
KERNEL = _make_kernel([
    (.707, -.75, 0., .945, .945, .384),
    (.293, 3.95, 3.43, .824, .824, .238),
])


def _sample(hr, kernel):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(hr)).to(device, torch.float32)
        x = x.permute(2, 0, 1).unsqueeze(1)
        k = torch.as_tensor(kernel, device=device)[None, None]
        sampled = F.conv2d(F.pad(x, (7, 7, 7, 7), mode="reflect"), k, stride=4)
        return sampled[:, 0].round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()


def degrade(hr):
    """Map an H-by-W uint8 RGB array to the source's fourfold smaller observation."""
    return _sample(hr, KERNEL)

