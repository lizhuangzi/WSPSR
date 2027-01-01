import cv2
import numpy as np


def degrade(hr):
    """Antialiased, pixel-centred cubic reduction with LR noise followed by 4:2:0 JPEG."""
    # For LR pixel i the HR centre is 4*i + 1.5. Anchor the filter at 4*i+2.
    distance = np.abs((np.arange(16, dtype=np.float64) - 7.5) / 4)
    inside = 1.5 * distance**3 - 2.5 * distance**2 + 1
    outside = -0.5 * distance**3 + 2.5 * distance**2 - 4 * distance + 2
    kernel = np.where(distance <= 1, inside, outside)
    kernel /= kernel.sum()
    filtered = cv2.sepFilter2D(hr, cv2.CV_64F, kernel, kernel,
                               anchor=(8, 8), borderType=cv2.BORDER_REFLECT)
    lr = np.rint(filtered[2::4, 2::4]).clip(0, 255).astype(np.uint8)
    # Sample a sparse RGB grid for a repeatable, image-specific noise draw.
    samples = np.ascontiguousarray(lr[::max(1, lr.shape[0]//5), ::max(1, lr.shape[1]//5)])
    rng = np.random.default_rng(np.random.SeedSequence([3109, *samples.reshape(-1).tolist()]))
    noise = rng.standard_normal(lr.shape, dtype=np.float32) * 7.0
    lr = np.rint(lr.astype(np.float32) + noise).clip(0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".jpg", lr[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 61])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


