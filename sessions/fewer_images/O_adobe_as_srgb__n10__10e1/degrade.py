import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Centered x4 sampling through an effective Gaussian point-spread function."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device, torch.float32)
    x = x.permute(2, 0, 1)[None]
    # Sample at 4*i + 1.5 using a 22-tap separable filter.
    z = torch.arange(22, device=device, dtype=x.dtype) - 10.5
    k = torch.exp(-0.5 * (z / 2.36).square())
    k = k / k.sum()
    def indices(n):
        v = torch.arange(-9, n + 9, device=device).remainder(2*n)
        return torch.minimum(v, 2*n-1-v)
    x = F.conv2d(x.index_select(3, indices(x.shape[3])),
                 k.view(1,1,1,-1).expand(3,1,1,-1), stride=(1,4), groups=3)
    x = F.conv2d(x.index_select(2, indices(x.shape[2])),
                 k.view(1,1,-1,1).expand(3,1,-1,1), stride=(4,1), groups=3)
    return x[0].permute(1,2,0).round().clamp(0,255).byte().cpu().numpy()


