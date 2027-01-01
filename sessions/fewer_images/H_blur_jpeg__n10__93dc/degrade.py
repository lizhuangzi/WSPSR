import numpy as np
import cv2
import torch
import torch.nn.functional as F


def degrade(hr):
    """Reduce a uint8 RGB image fourfold and apply the inferred source encoding."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1)[None].float()
    a = (torch.arange(16, device=device) - 7.5).abs() / 4
    k = torch.where(a <= 1, (1.5*a - 2.5)*a*a + 1, ((-0.5*a + 2.5)*a - 4)*a + 2)
    k = k / k.sum()
    x = torch.cat((x[..., :6].flip((-1,)), x, x[..., -6:].flip((-1,))), dim=-1)
    x = F.conv2d(x, k.view(1, 1, 1, 16).repeat(3, 1, 1, 1), stride=(1, 4), groups=3)
    x = torch.cat((x[:, :, :6].flip((-2,)), x, x[:, :, -6:].flip((-2,))), dim=-2)
    x = F.conv2d(x, k.view(1, 1, 16, 1).repeat(3, 1, 1, 1), stride=(4, 1), groups=3)
    rgb = x[0].clamp(0, 255).round().permute(1, 2, 0).byte().cpu().numpy()
    ok, encoded = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 41])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return np.ascontiguousarray(cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1])

