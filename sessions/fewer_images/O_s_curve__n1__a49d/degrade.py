import cv2
import numpy as np


def degrade(hr):
    """Return a centered 4x reduction with a low pass and RGB contrast response."""
    u = hr.astype(np.float32) / 255.
    u = cv2.GaussianBlur(u, (15, 15), 2.1, borderType=cv2.BORDER_REFLECT)
    u = cv2.resize(u, (u.shape[1] // 4, u.shape[0] // 4), interpolation=cv2.INTER_LINEAR)
    a = u.clip(0., 1.) ** 1.65
    b = (1. - u).clip(0., 1.) ** 1.65
    return np.ascontiguousarray(np.rint(255. * a / (a + b)).astype(np.uint8))

