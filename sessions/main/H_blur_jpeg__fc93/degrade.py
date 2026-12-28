import cv2
import numpy as np


def degrade(hr):
    """Antialiased Keys bicubic reduction by four, followed by 4:2:0 JPEG."""
    # Symmetric 16-tap filter centred halfway between the two central samples.
    d = np.abs((np.arange(16, dtype=np.float64) - 7.5) / 4)
    kernel = np.where(d <= 1, 1.5*d**3 - 2.5*d**2 + 1,
                      -0.5*d**3 + 2.5*d**2 - 4*d + 2)
    kernel /= kernel.sum()
    smooth = cv2.sepFilter2D(hr, cv2.CV_64F, kernel, kernel,
                             anchor=(8, 8), borderType=cv2.BORDER_REFLECT)
    lr = np.rint(smooth[2::4, 2::4]).clip(0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".jpg", lr[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 41])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1].copy()

