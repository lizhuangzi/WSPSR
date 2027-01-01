import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Estimate the source's two displaced exposure footprints on the HR grid."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.as_tensor(np.ascontiguousarray(hr), device=device)
    x = x.permute(2, 0, 1)[None].float()
    rng = torch.Generator(device=device).manual_seed(173)
    sensor = (x + 2.8 * torch.randn(x.shape, device=device, generator=rng)).clamp(0, 255)

    axis = torch.arange(-6, 12, device=device, dtype=torch.float32)
    row, col = torch.meshgrid(axis, axis, indexing='ij')
    variance = 1.13 ** 2
    primary = torch.exp(-((col - 1.5).square() + (row - 1.0).square()) / (2 * variance))
    echo = torch.exp(-((col - 6.5).square() + (row - 4.0).square()) / (2 * variance))
    kernel = 0.70 * primary / primary.sum() + 0.30 * echo / echo.sum()
    kernel = kernel.expand(3, 1, -1, -1).contiguous()

    # Reflect even on eight-pixel inputs, where the right halo equals the side.
    for dim in (2, 3):
        size = sensor.shape[dim]
        idx = torch.arange(-6, size + 8, device=device).remainder(2 * (size - 1))
        idx = torch.minimum(idx, 2 * (size - 1) - idx)
        sensor = sensor.index_select(dim, idx)
    lr = F.conv2d(sensor, kernel, stride=4, groups=3)
    return lr[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()

