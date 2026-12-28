import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Antialiased x4 reduction, LR blur and a repeatable draw of camera photometry."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1).float()
        u = ((torch.arange(16, device=device, dtype=torch.float32) - 7.5) / 4).abs()
        cubic = torch.where(u <= 1, 1.5*u**3 - 2.5*u**2 + 1,
                            -0.5*u**3 + 2.5*u**2 - 4*u + 2)
        cubic = cubic / cubic.sum()
        g = torch.exp(-0.5 * (torch.arange(-2, 3, device=device) / .575)**2)
        g = g / g.sum()
        # Symmetric boundary extension works even when an LR side is only two pixels.
        # The 16-tap HR filter is centred at 4*j+1.5; the LR filter is pixel-centred.
        for kernel, stride, pad in ((cubic, 4, 6), (g, 1, 2)):
            for dim in (2, 1):
                n = x.shape[dim]
                idx = torch.arange(-pad, n+pad, device=device).remainder(2*n)
                idx = torch.minimum(idx, 2*n-1-idx)
                strips = x.index_select(dim, idx).unfold(dim, len(kernel), stride)
                x = (strips * kernel).sum(-1)
        low = x.permute(1, 2, 0)
        y = (low * low.new_tensor([.299, .587, .114])).sum(2, keepdim=True)
        # Independent black/white uncertainty for an entire exposure.
        sample = np.ascontiguousarray(hr[::47, ::53]).reshape(-1).astype(np.uint64)
        seed = int(np.sum(sample * np.arange(1, sample.size + 1, dtype=np.uint64))) % 2**32
        rng = np.random.RandomState(seed)
        mean = float(y.mean())
        black = 8.5 + .09*(mean - 108.) + rng.uniform(-5., 5.)
        white = 238.5 + .055*(mean - 108.) + rng.uniform(-18., 18.)
        rgb = y + .75*(low - y)
        return (black + (white-black)*rgb/255.).round().clamp(0,255).byte().contiguous().cpu().numpy()

