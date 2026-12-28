import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Sample RGB through a centered Gaussian footprint with sigma two HR pixels."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device=device, dtype=torch.float32)
    x = x.permute(2, 0, 1).unsqueeze(0)

    positions = np.arange(20, dtype=np.float64) - 9.5
    weights = np.exp(-0.5 * (positions / 2.0) ** 2)
    weights /= weights.sum()
    k = torch.tensor(weights, device=device, dtype=x.dtype)
    pad = (len(weights) - 4) // 2

    # Half-sample symmetric extension, including for 8-pixel input sides.
    for axis in (3, 2):
        n = x.shape[axis]
        i = torch.arange(-pad, n + pad, device=device).remainder(2*n)
        i = torch.minimum(i, 2*n - 1 - i)
        x = x.index_select(axis, i)
        if axis == 3:
            kernel = k.view(1, 1, 1, -1).expand(3, 1, 1, -1)
            stride = (1, 4)
        else:
            kernel = k.view(1, 1, -1, 1).expand(3, 1, -1, 1)
            stride = (4, 1)
        x = F.conv2d(x, kernel, stride=stride, groups=3)
    return x[0].round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()
