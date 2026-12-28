import cv2
import numpy as np


NOISE_SD = 7.0
BLUR_HR = 1.7


def source_signal(hr):
    """Centred x4 Keys antialiasing kernel convolved with an HR Gaussian."""
    d = np.abs(np.arange(-6, 10, dtype=np.float64) - 1.5) / 4
    cubic = np.where(d <= 1, 1.5*d**3 - 2.5*d**2 + 1,
                     -.5*d**3 + 2.5*d**2 - 4*d + 2)
    radius = int(np.ceil(4 * BLUR_HR))
    g = np.exp(-.5*(np.arange(-radius, radius+1) / BLUR_HR)**2)
    k = np.convolve(cubic/cubic.sum(), g/g.sum()).astype(np.float32)
    a = 6 + radius
    filtered = cv2.sepFilter2D(hr, cv2.CV_32F, k, k, anchor=(a, a),
                               borderType=cv2.BORDER_REFLECT)
    return np.ascontiguousarray(filtered[::4, ::4])


def degrade(hr):
    """Return an RGB uint8 observation of a uint8 HR image."""
    signal = source_signal(hr)
    generator = np.random.default_rng(25041)
    noise = generator.standard_normal(signal.shape, dtype=np.float32)
    return np.clip(np.rint(signal + NOISE_SD * noise), 0, 255).astype(np.uint8)


