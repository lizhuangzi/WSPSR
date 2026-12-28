import cv2
import numpy as np


def degrade(hr):
    """Average each nonoverlapping 4x4 RGB region, then encode and decode JPEG 41."""
    h, w = hr.shape[:2]
    rgb = cv2.resize(hr, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    ok, stream = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 41])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return np.ascontiguousarray(cv2.imdecode(stream, cv2.IMREAD_COLOR)[:, :, ::-1])

