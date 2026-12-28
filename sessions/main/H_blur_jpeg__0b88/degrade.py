import numpy as np
import cv2

def degrade(hr):
    """Centered antialiased cubic reduction by four, followed by a JPEG round trip."""
    t = np.abs((np.arange(16, dtype=np.float64)-7.5)/4)
    w = np.where(t<=1, 1.5*t**3-2.5*t**2+1, -.5*t**3+2.5*t**2-4*t+2)
    w /= w.sum()
    smooth = cv2.sepFilter2D(hr, cv2.CV_64F, w, w, borderType=cv2.BORDER_REFLECT)
    lr = np.clip(np.rint(smooth[2::4,2::4]),0,255).astype(np.uint8)
    ok, bits = cv2.imencode(".jpg", lr[:,:,::-1], [cv2.IMWRITE_JPEG_QUALITY,41])
    if not ok:
        raise ValueError("JPEG encoder failed")
    return np.ascontiguousarray(cv2.imdecode(bits,cv2.IMREAD_COLOR)[:,:,::-1])

