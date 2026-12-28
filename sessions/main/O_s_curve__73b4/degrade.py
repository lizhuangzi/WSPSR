import numpy as np
import cv2


CURVE = "logistic"
STRENGTH = 1.55


def degrade(hr):
    """Map an RGB uint8 HR image to the source's modeled x4 LR observation."""
    # The even filter is centred at HR coordinate 4*j + 1.5.
    distance = np.abs((np.arange(16, dtype=np.float32) - 7.5) / 4)
    kernel = np.where(
        distance <= 1,
        1.5 * distance**3 - 2.5 * distance**2 + 1,
        -0.5 * distance**3 + 2.5 * distance**2 - 4 * distance + 2,
    )
    kernel /= kernel.sum()
    smooth = cv2.sepFilter2D(hr, cv2.CV_32F, kernel, kernel, borderType=cv2.BORDER_REFLECT)
    lr = cv2.GaussianBlur(smooth[2::4, 2::4], (5, 5), 0.55, borderType=cv2.BORDER_REFLECT)
    x = np.clip(lr / 255, 0, 1)
    low = x**STRENGTH
    x = low / (low + (1 - x)**STRENGTH)
    return np.rint(255*x).astype(np.uint8)

