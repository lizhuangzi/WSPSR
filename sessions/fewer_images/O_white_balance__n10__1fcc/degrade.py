import cv2
import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Simulate the source on HWC uint8 RGB. Also accepts BCHW uint8 batches."""
    dist = np.arange(16, dtype=np.float32) - 7.5
    u = np.abs(dist) / 4
    cubic = np.where(u < 1, 1.5*u**3 - 2.5*u**2 + 1,
                     -0.5*u**3 + 2.5*u**2 - 4*u + 2)
    gaussian = np.exp(-0.5*(dist/1.55)**2)
    kernel = .45*cubic/cubic.sum() + .55*gaussian/gaussian.sum()
    gains = [233/255, 1., 1.10]

    if isinstance(hr, torch.Tensor):
        k = torch.from_numpy(kernel).to(hr.device)
        x = hr.float()
        # Half-sample symmetry includes the endpoint pixel in the extension.
        x = torch.cat([x[..., :6].flip([-1]), x, x[..., -6:].flip([-1])], -1)
        x = F.conv2d(x, k.view(1,1,1,16).expand(3,1,1,16), stride=(1,4), groups=3)
        x = torch.cat([x[:, :, :6].flip([-2]), x, x[:, :, -6:].flip([-2])], -2)
        x = F.conv2d(x, k.view(1,1,16,1).expand(3,1,16,1), stride=(4,1), groups=3)
        x = (x/255).clamp(0,1).pow(1.20)
        x = x + .36*x*(1-x)*(2*x-1)
        gain = x.new_tensor(gains).view(1,3,1,1)
        return (x*gain).clamp(0,1).mul(255).round().byte()

    filtered = cv2.sepFilter2D(hr, cv2.CV_32F, kernel, kernel,
                               borderType=cv2.BORDER_REFLECT)
    x = np.clip(filtered[2::4, 2::4]/255., 0, 1)**1.20
    x = x + .36*x*(1-x)*(2*x-1)
    return np.rint(255*np.clip(x*np.array(gains, dtype=np.float32),0,1)).astype(np.uint8)

