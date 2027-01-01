import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Convert a uint8 RGB image to a source-like quarter-resolution observation."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image = torch.as_tensor(np.ascontiguousarray(hr), device=device)
    image = image.permute(2, 0, 1)[None].float()

    # Integrate across each 4x4 footprint in a mildly nonlinear intensity space.
    offsets = torch.arange(-4, 8, device=device, dtype=image.dtype)
    centers = torch.arange(4, device=device, dtype=image.dtype)
    taps = torch.exp(-0.5 * ((offsets[:, None] - centers) / 0.95).square()).sum(1)
    taps = taps / taps.sum()
    kernel = torch.outer(taps, taps).expand(3, 1, 12, 12).contiguous()
    signal = F.conv2d(F.pad(image.pow(1.25), (4, 4, 4, 4), mode="reflect"),
                      kernel, stride=4, groups=3).clamp_min_(0).pow_(0.8)

    # Moment approximation for averaging clipped noisy samples near black/white.
    read_sd = 2.55
    distance = torch.minimum(signal, 255 - signal).clamp_min_(0)
    t = (distance / read_sd).clamp_max_(8)
    density = (-0.5 * t.square()).exp() * 0.3989422804
    tail = 0.5 * torch.erfc(t * 0.7071067812)
    shift = read_sd * density - distance * tail
    signal = signal + torch.where(signal < 127.5, shift, -shift)
    variance = (read_sd**2 - (read_sd**2 + distance.square()) * tail
                + distance * read_sd * density - 2 * distance * shift - shift.square())

    generator = torch.Generator(device=device).manual_seed(137)
    noise = torch.randn(signal.shape, generator=generator, device=device)
    taps = signal.new_tensor([0.19, 1.0, 0.19])
    kernel = torch.outer(taps, taps) / taps.square().sum()
    noise = F.conv2d(F.pad(noise, (1, 1, 1, 1), mode="replicate"),
                     kernel.expand(3, 1, 3, 3).contiguous(), groups=3)
    signal += noise * (variance.clamp_min_(0) / 24).sqrt()
    signal *= signal.new_tensor([0.915, 1.0, 1.09]).view(1, 3, 1, 1)
    return signal.round().clamp_(0, 255)[0].permute(1, 2, 0).byte().cpu().numpy()

