import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Convolve RGB at HR resolution and average each aligned 4x4 area."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    q = torch.arange(-9, 10, device=device, dtype=torch.float64)
    y, x = torch.meshgrid(q, q, indexing='ij')
    theta = np.deg2rad(77.5)
    major = x * np.cos(theta) + y * np.sin(theta)
    minor = -x * np.sin(theta) + y * np.cos(theta)
    blur = torch.exp(-0.5 * ((major / 2.4) ** 2 + (minor / 1.10) ** 2))
    box = torch.ones(1, 1, 4, 4, dtype=q.dtype, device=device)
    kernel = F.conv2d(box, blur[None, None], padding=18)
    kernel = (kernel / kernel.sum()).float()
    img = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1)[:, None].float()
    # Half-sample symmetric extension also covers small input sizes.
    def indices(n):
        j = torch.arange(-9, n + 9, device=device).remainder(2 * n)
        return torch.minimum(j, 2 * n - 1 - j)
    img = img.index_select(2, indices(img.shape[2])).index_select(3, indices(img.shape[3]))
    lr = F.conv2d(img, kernel, stride=4)
    return lr[:, 0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()


