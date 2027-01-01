import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Centered fourfold reduction with a tilted elliptical PSF and prefilter noise."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device, torch.float32)
    x = x.permute(2, 0, 1).unsqueeze(0)
    rng = torch.Generator(device=device).manual_seed(731)
    noise = torch.randn(x.shape, device=device, generator=rng)
    neighbor = F.pad(noise, (1, 1, 1, 1), mode="reflect")
    adjacent = (neighbor[:, :, :-2, 1:-1] + neighbor[:, :, 2:, 1:-1]
                + neighbor[:, :, 1:-1, :-2] + neighbor[:, :, 1:-1, 2:])
    noise = (noise + .055 * adjacent) / np.sqrt(1 + 4 * .055**2)
    x = (x + 2.65 * noise).clamp(0, 255)
    taps = torch.arange(16, device=device, dtype=torch.float32) - 7.5
    y, u = torch.meshgrid(taps, taps, indexing="ij")
    angle = np.deg2rad(21.)
    major = u * np.cos(angle) + y * np.sin(angle)
    minor = y * np.cos(angle) - u * np.sin(angle)
    k = torch.exp(-0.5 * ((major / 2.25)**2 + (minor / 1.30)**2))
    k = (k / k.sum()).expand(3, 1, 16, 16).contiguous()
    out = F.conv2d(F.pad(x, (6, 6, 6, 6), mode="reflect"), k, stride=4, groups=3)
    return out[0].round().clamp(0, 255).permute(1, 2, 0).byte().cpu().numpy()

