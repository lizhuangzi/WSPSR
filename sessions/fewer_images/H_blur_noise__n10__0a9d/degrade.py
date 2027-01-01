import cv2
import numpy as np


# Keys cubic weights for a center at 4*j + 1.5, convolved with the HR blur.
_u = np.abs((np.arange(16, dtype=np.float64) - 7.5) / 4)
_cubic = np.where(_u < 1, 1.5 * _u**3 - 2.5 * _u**2 + 1,
                  -0.5 * _u**3 + 2.5 * _u**2 - 4 * _u + 2)
KERNEL = np.convolve(_cubic / _cubic.sum(), cv2.getGaussianKernel(13, 1.50).ravel())


def degrade(hr):
    """Simulate the x4 source observation for an 8-bit RGB image."""
    smooth = cv2.sepFilter2D(hr, cv2.CV_32F, KERNEL, KERNEL, borderType=cv2.BORDER_REFLECT)
    signal = smooth[2::4, 2::4].clip(0, 255)
    h, w = hr.shape[:2]
    seed = [3907, h, w, *hr[h // 2, w // 2].tolist()]
    noise = np.random.default_rng(seed).standard_normal(signal.shape, dtype=np.float32)
    return np.ascontiguousarray(np.rint(signal + 7.0 * noise).clip(0, 255).astype(np.uint8))

