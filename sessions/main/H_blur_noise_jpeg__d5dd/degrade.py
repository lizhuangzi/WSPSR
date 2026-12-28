"""Approximate the source optics, sampling, noise and final JPEG coding."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr, *, vertical_side=0.110, horizontal_side=0.010, rgb_sigma=7.0):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1)[None].float()
    x = F.interpolate(x, scale_factor=0.25, mode='bicubic', align_corners=False, antialias=True)

    # Residual blur relative to the antialiased x4 kernel, in LR coordinates.
    for axis, side in ((2, vertical_side), (3, horizontal_side)):
        coeff = x.new_tensor([side, 1 - 2 * side, side])
        if axis == 2:
            kernel, padding = coeff.view(1, 1, 3, 1), (0, 0, 1, 1)
        else:
            kernel, padding = coeff.view(1, 1, 1, 3), (1, 1, 0, 0)
        x = F.conv2d(F.pad(x, padding, mode='replicate'), kernel.expand(3, 1, *kernel.shape[2:]), groups=3)

    # Seed the same CPU RNG on either device, with a distinct stream for each source view.
    seed = (int(hr.shape[0]) * 65537 + int(hr.shape[1]) * 257 + int(hr[0, 0, 0])) % (2**32)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(tuple(x.shape), dtype=np.float32)
    x = x + rgb_sigma * torch.from_numpy(noise).to(device)
    rgb = x[0].round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
    ok, encoded = cv2.imencode('.jpg', rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 61])
    if not ok:
        raise ValueError('JPEG encoding failed')
    return np.ascontiguousarray(cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1])


