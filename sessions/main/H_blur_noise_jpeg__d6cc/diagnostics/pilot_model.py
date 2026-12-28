import cv2
import numpy as np
import torch


def degrade(hr):
    """Antialiased Keys bicubic reduction followed by a quality-61 JPEG round trip."""
    # Use the same symmetric extension and half-pixel centers as the original resize.
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1).double()
    for axis in (1, 2):
        n = x.shape[axis]
        offsets = torch.arange(-7, 9, device=device)
        centers = torch.arange(n // 4, device=device) * 4 + 1
        idx = centers[:, None] + offsets[None, :]
        dist = (offsets.double() - 0.5).abs() / 4
        w = torch.where(dist <= 1, 1.5 * dist**3 - 2.5 * dist**2 + 1,
                        -0.5 * dist**3 + 2.5 * dist**2 - 4 * dist + 2) / 4
        idx = idx.remainder(2 * n)
        idx = torch.minimum(idx, 2 * n - 1 - idx)
        cols = x.movedim(axis, -1)
        x = (cols[..., idx] @ w).movedim(-1, axis)
    image = x.round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
    ok, encoded = cv2.imencode('.jpg', np.ascontiguousarray(image[..., ::-1]),
                               [cv2.IMWRITE_JPEG_QUALITY, 61])
    if not ok:
        raise RuntimeError('JPEG encoding failed')
    return np.ascontiguousarray(cv2.imdecode(encoded, cv2.IMREAD_COLOR)[..., ::-1])

