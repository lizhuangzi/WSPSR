import numpy as np
import torch
import torch.nn.functional as F


def _reduce(hr, sigma, box_share=0.):
    """Fourfold antialiased reduction with optical blur and radial light falloff."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    h, w = hr.shape[:2]
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device=device, dtype=torch.float32)
    x = x.permute(2, 0, 1).unsqueeze(0)
    # Convolve the pixel-centred cubic reduction kernel with an optical Gaussian.
    t = (torch.arange(16, device=device) - 7.5).abs() / 4
    cubic = torch.where(t <= 1, 1.5*t**3 - 2.5*t**2 + 1,
                        -0.5*t**3 + 2.5*t**2 - 4*t + 2)
    u = torch.arange(-5, 6, device=device)
    blur = torch.exp(-0.5 * (u / sigma)**2)
    kernel = F.conv1d(cubic.view(1, 1, -1), blur.view(1, 1, -1), padding=10).flatten()
    kernel /= kernel.sum()
    if box_share:
        box = torch.zeros_like(kernel)
        start = (len(box)-4)//2
        box[start:start+4] = .25
        optical = torch.exp(-.5*(u/1.4)**2)
        optical /= optical.sum()
        box = F.conv1d(box.view(1,1,-1), optical.view(1,1,-1), padding=5).flatten()
        kernel = (1-box_share)*kernel + box_share*box
    pad = (len(kernel) - 4) // 2

    def symmetric_indices(n):
        idx = torch.arange(-pad, n + pad, device=device) % (2*n)
        return torch.minimum(idx, 2*n - 1 - idx)

    x = F.conv2d(x.index_select(3, symmetric_indices(w)), kernel.view(1, 1, 1, -1).repeat(3, 1, 1, 1),
                 stride=(1, 4), groups=3)
    x = F.conv2d(x.index_select(2, symmetric_indices(h)), kernel.view(1, 1, -1, 1).repeat(3, 1, 1, 1),
                 stride=(4, 1), groups=3)
    lh, lw = x.shape[-2:]
    yy = torch.arange(lh, device=device) - (lh - 1)/2
    xx = torch.arange(lw, device=device) - (lw - 1)/2
    radius2 = 4*(yy[:, None]**2 + xx[None, :]**2)/(lh**2 + lw**2)
    gain = 1 - 0.20*radius2 - 0.03*radius2**2
    return (x.clamp(0, 255)*gain).round().clamp(0, 255)[0].permute(1, 2, 0).byte().cpu().numpy()


def degrade(hr):
    return _reduce(hr, 1.0, box_share=.70)

