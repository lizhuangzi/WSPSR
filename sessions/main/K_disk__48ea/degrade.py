import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Filter gamma-coded RGB with the fitted aperture and decimate fourfold."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image = torch.as_tensor(np.ascontiguousarray(hr), device=device)
    image = image.permute(2, 0, 1).unsqueeze(0).float()
    # aperture_r3.41_soft0.8. Rows are symmetric about the first LR center at HR (1.5, 1.5).
    weights = torch.tensor([
        [0, 0, 7.309947978e-05, 0.009493646212, 0.009493646212, 7.309947978e-05, 0, 0],
        [0, 0.009493646212, 0.02767160907, 0.02767160907, 0.02767160907, 0.02767160907, 0.009493646212, 0],
        [7.309947978e-05, 0.02767160907, 0.02767160907, 0.02767160907, 0.02767160907, 0.02767160907, 0.02767160907, 7.309947978e-05],
        [0.009493646212, 0.02767160907, 0.02767160907, 0.02767160907, 0.02767160907, 0.02767160907, 0.02767160907, 0.009493646212],
        [0.009493646212, 0.02767160907, 0.02767160907, 0.02767160907, 0.02767160907, 0.02767160907, 0.02767160907, 0.009493646212],
        [7.309947978e-05, 0.02767160907, 0.02767160907, 0.02767160907, 0.02767160907, 0.02767160907, 0.02767160907, 7.309947978e-05],
        [0, 0.009493646212, 0.02767160907, 0.02767160907, 0.02767160907, 0.02767160907, 0.009493646212, 0],
        [0, 0, 7.309947978e-05, 0.009493646212, 0.009493646212, 7.309947978e-05, 0, 0]
    ], dtype=torch.float32, device=device)
    pad = (weights.shape[0] - 4) // 2
    for axis in (2, 3):
        length = image.shape[axis]
        index = torch.arange(-pad, length+pad, device=device) % (2*length)
        image = image.index_select(axis, torch.minimum(index, 2*length-1-index))
    low = F.conv2d(image, weights.expand(3, 1, -1, -1), stride=4, groups=3)
    return low[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()
