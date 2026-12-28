"""SR project, round `sr_lq` (protocol_log.md 2026-12-26): four pipelines with a step outside the blur / noise / JPEG family
that changes the LUMINANCE locally (group L), after a Gaussian blur kernel. Purpose: in the main table three of the four O
pipelines are colour steps that hardly enter PSNR-Y, and the fourth is a global tone map. Every parameter is drawn once from
RandomState(SEED) within the range written beside it; nothing is tuned by hand. Steps act on the LR image (float 0..1).
CONDITIONS: (name, description, fn(hr uint8 tensor (H, W, 3), seed) -> uint8 (H/4, W/4, 3)), as sr_main_conds.CONDITIONS.
"""
import numpy as np
import torch
import torch.nn.functional as F
from sr_main_conds import k_aniso, pipe, lin, enc

SEED = 20261226


def _conv(x, k):
    """x (1, C, h, w), k (3, 3) or (n, n): the same kernel on every channel, reflect padding."""
    c, p = x.shape[1], k.shape[-1] // 2
    kt = torch.as_tensor(k, dtype=x.dtype, device=x.device)[None, None].repeat(c, 1, 1, 1)
    return F.conv2d(F.pad(x, (p, p, p, p), mode="reflect"), kt, groups=c)


def s_demosaic():
    """The LR image is sampled on an RGGB Bayer pattern (R at even row / even column) and demosaiced bilinearly."""
    def f(x, seed):
        h, w = x.shape[-2:]
        yy, xx = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij")
        m = torch.stack([(yy % 2 == 0) & (xx % 2 == 0), (yy + xx) % 2 == 1, (yy % 2 == 1) & (xx % 2 == 1)]).to(x.dtype)[None]
        kg = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4
        kc = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4
        s = x * m
        return torch.cat([_conv(s[:, :1], kc), _conv(s[:, 1:2], kg), _conv(s[:, 2:], kc)], 1)
    return f


def s_sharpen(amount, sigma):
    """Unsharp mask in the camera: y = x + amount * (x - Gaussian_sigma(x)), clipped; sigma in LR pixels."""
    r = int(np.ceil(3 * sigma)); o = np.arange(-r, r + 1)
    g = np.exp(-o ** 2 / (2 * sigma ** 2)); k = np.outer(g, g); k = (k / k.sum()).astype(np.float32)
    return lambda x, seed: x + amount * (x - _conv(x, k))


def s_lateral(e):
    """Lateral chromatic aberration: red magnified by 1 + e and blue by 1 - e about the image centre (bilinear resampling)."""
    def f(x, seed):
        h, w = x.shape[-2:]
        ys, xs = torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype), torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        out = []
        for c, s in enumerate((1 + e, 1.0, 1 - e)):
            grid = torch.stack([gx / s, gy / s], -1)[None]
            out.append(F.grid_sample(x[:, c:c + 1], grid, mode="bilinear", padding_mode="reflection", align_corners=True))
        return torch.cat(out, 1)
    return f


def s_vignette(a):
    """Vignetting in linear light: gain 1 - a * r^2, r = distance from the centre over the half diagonal."""
    def f(x, seed):
        h, w = x.shape[-2:]
        ys, xs = torch.arange(h, device=x.device, dtype=x.dtype) - (h - 1) / 2, torch.arange(w, device=x.device, dtype=x.dtype) - (w - 1) / 2
        r2 = (ys[:, None] ** 2 + xs[None] ** 2) / (((h - 1) / 2) ** 2 + ((w - 1) / 2) ** 2)
        return enc(lin(x) * (1 - a * r2)[None, None])
    return f


def build():
    r = np.random.RandomState(SEED)
    U = lambda a, b: float(r.uniform(a, b))
    P, out = {}, []

    def add(tag, desc, k, *steps):
        out.append((f"L:{tag}", desc, pipe(k, *steps)))

    s = U(1.6, 2.6)
    P["L1"] = dict(sigma=s)
    add("demosaic", "Gaussian blur; RGGB Bayer sampling and bilinear demosaicing of the LR image", k_aniso(s, s, 0), s_demosaic())
    s, a, sg = U(1.6, 2.6), U(1.0, 2.0), U(0.8, 1.6)
    P["L2"] = dict(sigma=s, amount=a, usm_sigma=sg)
    add("oversharpen", "Gaussian blur; unsharp mask on the LR image", k_aniso(s, s, 0), s_sharpen(a, sg))
    s, e = U(1.6, 2.6), U(0.006, 0.012)
    P["L3"] = dict(sigma=s, e=e)
    add("lateral_ca", "Gaussian blur; lateral chromatic aberration", k_aniso(s, s, 0), s_lateral(e))
    s, a = U(1.6, 2.6), U(0.4, 0.7)
    P["L4"] = dict(sigma=s, a=a)
    add("vignette", "Gaussian blur; vignetting in linear light", k_aniso(s, s, 0), s_vignette(a))
    return out, P


CONDITIONS, PARAMS = build()

if __name__ == "__main__":
    import json
    print(json.dumps(PARAMS, indent=1))
    hr = torch.from_numpy(np.random.RandomState(0).randint(0, 256, (96, 128, 3)).astype(np.uint8))
    flat = torch.full((96, 128, 3), 128, dtype=torch.uint8)
    for n, d, f in CONDITIONS:
        a, b = f(hr, 5), f(hr, 5)
        print(n, tuple(a.shape), a.dtype, "repeatable", bool(torch.equal(a, b)), "| flat grey 128 -> centre", f(flat, 1)[12, 16].tolist(), "corner", f(flat, 1)[0, 0].tolist())
