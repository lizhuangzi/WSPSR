import cv2
import numpy as np

# Counts of 8 x 8 subpixel samples inside a disk of radius 3.4 HR pixels.
# The aperture is centered between the four central HR pixels.
_APERTURE = np.array([
    [0,  0,  5, 22, 22,  5,  0,  0],
    [0, 21, 61, 64, 64, 61, 21,  0],
    [5, 61, 64, 64, 64, 64, 61,  5],
    [22,64, 64, 64, 64, 64, 64, 22],
    [22,64, 64, 64, 64, 64, 64, 22],
    [5, 61, 64, 64, 64, 64, 61,  5],
    [0, 21, 61, 64, 64, 61, 21,  0],
    [0,  0,  5, 22, 22,  5,  0,  0],
], dtype=np.float32)
_APERTURE /= _APERTURE.sum()


def degrade(hr):
    """Integrate RGB over a circular aperture and sample at 4x spacing."""
    filtered = cv2.filter2D(hr.astype(np.float32), -1, _APERTURE,
                            borderType=cv2.BORDER_REFLECT)
    # OpenCV anchors the even filter at (4, 4). Index 2 centers it at 1.5.
    lr = filtered[2::4, 2::4]
    return np.ascontiguousarray(lr.round().clip(0, 255).astype(np.uint8))

