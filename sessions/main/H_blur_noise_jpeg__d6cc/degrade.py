import cv2
import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Return a registered x4 source simulation for an H by W by 3 uint8 RGB image."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1).double()
    # Fuse a Gaussian PSF and the antialiased Keys kernel at the half-pixel resize centers.
    taps = torch.arange(-7, 9, device=device)
    dist = (taps.double() - .5).abs() / 4
    cubic = torch.where(dist <= 1, 1.5*dist**3 - 2.5*dist**2 + 1,
                        -.5*dist**3 + 2.5*dist**2 - 4*dist + 2) / 4
    for axis, sigma in [(1, 1.30), (2, .70)]:
        radius = int(np.ceil(3*sigma))
        g = torch.arange(-radius, radius+1, dtype=torch.float64, device=device)
        g = torch.exp(-.5*(g/sigma)**2)
        kernel = F.conv1d(cubic[None,None], (g/g.sum())[None,None],
                          padding=2*radius).flatten()
        n = x.shape[axis]
        centers = torch.arange(n//4, device=device)*4+1
        idx = centers[:,None]+torch.arange(-7-radius, 9+radius, device=device)
        idx = idx.remainder(2*n)
        idx = torch.minimum(idx, 2*n-1-idx)
        x = (x.movedim(axis,-1)[...,idx] @ kernel).movedim(-1,axis)
    clean = x.round().clamp(0,255).permute(1,2,0).float().cpu().numpy()
    # A content-derived seed gives each scene a reproducible noise realization.
    seed = int(hr[::41,::37].sum(dtype=np.uint64)) + 65537*hr.shape[0] + hr.shape[1]
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(clean.shape, dtype=np.float32)
    image = np.clip(np.rint(clean + 6.65*noise),0,255).astype(np.uint8)
    ok, encoded = cv2.imencode('.jpg', np.ascontiguousarray(image[...,::-1]),
                               [cv2.IMWRITE_JPEG_QUALITY, 61])
    if not ok:
        raise RuntimeError('JPEG encoding failed')
    return np.ascontiguousarray(cv2.imdecode(encoded, cv2.IMREAD_COLOR)[...,::-1])

