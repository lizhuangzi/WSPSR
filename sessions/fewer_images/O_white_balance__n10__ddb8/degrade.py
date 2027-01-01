import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Simulate the source in RGB code-value space."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1)[None].float() / 255
    # Duplicate the extreme samples under half-sample symmetric extension.
    h, w = x.shape[-2:]
    def reflect_indices(size):
        idx = torch.arange(-8, size + 8, device=device).remainder(2 * size)
        return torch.minimum(idx, 2 * size - 1 - idx)
    x = x.index_select(2, reflect_indices(h)).index_select(3, reflect_indices(w))
    x = F.interpolate(x, scale_factor=0.25, mode='bicubic', align_corners=False, antialias=True)
    x = x[0, :, 2:-2, 2:-2].clamp(0, 1)
    gains = x.new_tensor([233 / 255, 1.0, 1.10])[:, None, None]
    y = x.pow(1.30) * gains
    return (y.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()

