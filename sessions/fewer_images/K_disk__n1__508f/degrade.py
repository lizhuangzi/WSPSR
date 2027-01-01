import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Reduce RGB by four on a centered grid, in two half-scale stages."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device, torch.float32)
    x = x.permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        rng = torch.Generator(device=device).manual_seed(508)
        noise = torch.randn(x.shape, device=device, generator=rng)
        # A short correlation length models read noise before reduction.
        tap = torch.arange(-3, 4, device=device, dtype=x.dtype)
        g = torch.exp(-0.5 * (tap / 0.48).square())
        g = g / g.square().sum().sqrt()
        noise = F.conv2d(F.pad(noise, (3, 3, 3, 3), mode="reflect"),
                         (g[:, None] * g).expand(3, 1, -1, -1), groups=3)
        x = (x + 2.63 * noise).clamp_(0, 255)
        x = F.interpolate(x, scale_factor=0.5, mode="bicubic",
                          align_corners=False, antialias=True).clamp_(0, 255)
        # The even stencil samples the center of the intermediate 2x2 cell.
        coord = torch.arange(10, device=device, dtype=x.dtype) - 4.5
        k = torch.exp(-0.5 * (coord / 0.96).square())
        k = k / k.sum()
        kernel = (k[:, None] * k).expand(3, 1, -1, -1).contiguous()
        mode = "reflect" if min(x.shape[-2:]) > 4 else "replicate"
        x = F.conv2d(F.pad(x, (4, 4, 4, 4), mode=mode), kernel,
                     stride=2, groups=3)
        return x[0].round().clamp_(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()


