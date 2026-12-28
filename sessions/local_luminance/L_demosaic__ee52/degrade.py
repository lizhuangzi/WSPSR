import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Simulate x4 optical sampling followed by bilinear RGGB demosaicing."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        x = torch.as_tensor(np.ascontiguousarray(hr), device=device).permute(2, 0, 1)[None].float()
        # Midpoint between the two central HR pixels of each four-pixel bin.
        offsets = torch.arange(-8, 12, device=device, dtype=torch.float32)
        kernel = torch.exp(-0.5 * ((offsets - 1.5) / 2.15).square())
        kernel = kernel / kernel.sum()

        def reflected(n):
            coords = torch.arange(-8, n + 8, device=device).remainder(2 * n)
            return torch.minimum(coords, 2 * n - 1 - coords)

        x = F.conv2d(x.index_select(3, reflected(x.shape[3])),
                     kernel.view(1, 1, 1, -1).expand(3, 1, 1, -1), stride=(1, 4), groups=3)
        x = F.conv2d(x.index_select(2, reflected(x.shape[2])),
                     kernel.view(1, 1, -1, 1).expand(3, 1, -1, 1), stride=(4, 1), groups=3)
        bayer = torch.zeros_like(x)
        bayer[:, 0, ::2, ::2] = x[:, 0, ::2, ::2]
        bayer[:, 1, ::2, 1::2] = x[:, 1, ::2, 1::2]
        bayer[:, 1, 1::2, ::2] = x[:, 1, 1::2, ::2]
        bayer[:, 2, 1::2, 1::2] = x[:, 2, 1::2, 1::2]
        kernels = x.new_tensor([[[1, 2, 1], [2, 4, 2], [1, 2, 1]],
                                [[0, 1, 0], [1, 4, 1], [0, 1, 0]],
                                [[1, 2, 1], [2, 4, 2], [1, 2, 1]]])[:, None] / 4
        out = F.conv2d(F.pad(bayer, (1, 1, 1, 1), mode="reflect"), kernels, groups=3)
        return out[0].round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()

