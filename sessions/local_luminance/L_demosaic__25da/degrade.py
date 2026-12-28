import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Optical low-pass, centered x4 sampling, RGGB selection and bilinear RGB."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device=device, dtype=torch.float32)
    x = x.permute(2, 0, 1)[None]
    # Even support centers the filter halfway between the middle two HR pixels.
    t = torch.arange(-7.5, 8, device=device)
    taps = torch.softmax(-0.5 * (t / 2.0).square(), dim=0)
    kernel = (taps[:, None] * taps[None, :]).expand(3, 1, 16, 16).contiguous()
    low = F.conv2d(F.pad(x, (6, 6, 6, 6), mode="replicate"), kernel, stride=4, groups=3)
    low[:, 0, 1::2, :] = 0
    low[:, 0, :, 1::2] = 0
    low[:, 2, ::2, :] = 0
    low[:, 2, :, ::2] = 0
    low[:, 1, ::2, ::2] = 0
    low[:, 1, 1::2, 1::2] = 0
    rb = x.new_tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4
    green = x.new_tensor([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4
    kernel = torch.stack([rb, green, rb])[:, None]
    rgb = F.conv2d(F.pad(low, (1, 1, 1, 1), mode="reflect"), kernel, groups=3)
    return rgb[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()

