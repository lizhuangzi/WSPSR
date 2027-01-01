import cv2
import numpy as np
import torch


def degrade(hr):
    """Effective optical blur, centered cubic x4 reduction, LR noise and JPEG."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    yy, xx = np.mgrid[-5:6, -5:6]
    angle = np.deg2rad(8.0)
    narrow = xx * np.cos(angle) + yy * np.sin(angle)
    wide = -xx * np.sin(angle) + yy * np.cos(angle)
    kernel = np.exp(-0.5 * ((narrow / 0.60)**2 + (wide / 1.40)**2))
    hr = cv2.filter2D(hr, cv2.CV_32F, kernel / kernel.sum(), borderType=cv2.BORDER_REFLECT_101)
    rgb = torch.from_numpy(np.ascontiguousarray(hr)).to(device).float()
    # Fourfold antialiased Keys cubic (a=-0.5), with symmetric extension.
    for axis in (0, 1):
        n = rgb.shape[axis]
        offsets = torch.arange(-7, 9, device=device)
        distance = ((offsets - 0.5) / 4).abs()
        weights = torch.where(distance <= 1, 1.5 * distance**3 - 2.5 * distance**2 + 1,
                              -0.5 * distance**3 + 2.5 * distance**2 - 4 * distance + 2) / 4
        indices = (torch.arange(n // 4, device=device)[:, None] * 4 + 1 + offsets) % (2 * n)
        indices = torch.minimum(indices, 2 * n - 1 - indices)
        samples = rgb.movedim(axis, 0)[indices]
        rgb = (samples * weights.view(1, 16, 1, 1)).sum(1).movedim(0, axis)
    rng = torch.Generator(device=device).manual_seed(714)
    rgb = rgb + 7.0 * torch.randn(rgb.shape, generator=rng, device=device)
    lr = rgb.round().clamp(0, 255).byte().cpu().numpy()
    ok, data = cv2.imencode(".jpg", lr[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 61])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return np.ascontiguousarray(cv2.imdecode(data, cv2.IMREAD_COLOR)[:, :, ::-1])
