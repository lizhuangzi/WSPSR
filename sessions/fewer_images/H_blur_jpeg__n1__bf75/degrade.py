import cv2
import numpy as np


def degrade(hr):
    """Centered antialiased x4 Keys cubic, then a 4:2:0 JPEG round trip."""
    distance = np.abs(np.arange(-6, 10, dtype=np.float64) - 1.5) / 4
    kernel = np.where(distance <= 1,
                      1.5 * distance**3 - 2.5 * distance**2 + 1,
                      -0.5 * distance**3 + 2.5 * distance**2 - 4 * distance + 2)
    kernel /= kernel.sum()
    # Both output centers and the symmetric extension agree with R.bicubic.
    low = cv2.sepFilter2D(hr, cv2.CV_64F, kernel, kernel, anchor=(6, 6),
                          borderType=cv2.BORDER_REFLECT)[::4, ::4]
    low = np.clip(np.rint(low), 0, 255).astype(np.uint8)
    ok, data = cv2.imencode(".jpg", low[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 41])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return np.ascontiguousarray(cv2.imdecode(data, cv2.IMREAD_COLOR)[:, :, ::-1])
