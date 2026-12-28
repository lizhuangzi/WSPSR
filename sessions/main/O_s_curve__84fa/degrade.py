import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Blur and sample each RGB channel at x4, then encode and quantize."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.as_tensor(np.ascontiguousarray(hr), device=device)
    x = x.permute(2, 0, 1).unsqueeze(0).float() / 255
    offsets = torch.arange(-14.5, 15, device=device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (offsets / 2.38).square())
    kernel /= kernel.sum()

    # The first sample is centred at 1.5 on the HR integer pixel grid.
    # Explicit reflection accommodates even the smallest permitted input.
    def reflected(n):
        index = torch.arange(-13, n + 13, device=device).remainder(2 * (n - 1))
        return torch.minimum(index, 2 * (n - 1) - index)

    horizontal = kernel.view(1, 1, 1, -1).expand(3, 1, 1, -1)
    vertical = kernel.view(1, 1, -1, 1).expand(3, 1, -1, 1)
    x = F.conv2d(x.index_select(3, reflected(x.shape[3])), horizontal, stride=(1, 4), groups=3)
    x = F.conv2d(x.index_select(2, reflected(x.shape[2])), vertical, stride=(4, 1), groups=3)
    v = x[0].clamp(0, 1)
    smoothstep = v.square() * (3 - 2 * v)
    cosine = (1 - torch.cos(torch.pi * v)) * 0.5
    encoded = (smoothstep + cosine) * 0.5
    return encoded.mul(255).round().byte().permute(1, 2, 0).cpu().numpy()

