"""SR project, main-table round (protocol_log.md 2026-12-18): ten pipelines not used in any earlier round.
Three groups: K (a blur kernel only), H (blur, noise, JPEG: inside the high-order degradation family of BSRGAN / Real-ESRGAN),
O (a colour or tone step outside that family, after a blur kernel). Every parameter is drawn once from RandomState(SEED)
within the ranges written beside it; nothing is tuned by hand. Kernels are 24 x 24, reflect padding, sampled at 4j + 1.5.
CONDITIONS: (name, description, fn(hr uint8 tensor (H, W, 3), seed) -> uint8 (H/4, W/4, 3)), as sr_kmix_conds.CONDITIONS.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

SEED = 20261218
O = np.arange(24) - 11.5
YY, XX = np.meshgrid(O, O, indexing="ij")


def norm(k):
    k = np.maximum(k, 0)
    return k / k.sum()


def k_aniso(s1, s2, deg):
    t = np.deg2rad(deg)
    u, v = XX * np.cos(t) + YY * np.sin(t), -XX * np.sin(t) + YY * np.cos(t)
    return norm(np.exp(-u ** 2 / (2 * s1 ** 2) - v ** 2 / (2 * s2 ** 2)))


def k_disk(r):
    return norm(np.clip(r + 0.5 - np.sqrt(XX ** 2 + YY ** 2), 0, 1))


def k_ghost(s, dist, deg, w):
    """Double image: two isotropic Gaussians of width s, `dist` HR pixels apart, weights w and 1 - w."""
    t = np.deg2rad(deg)
    dx, dy = dist / 2 * np.cos(t), dist / 2 * np.sin(t)
    g = lambda cx, cy: np.exp(-((XX - cx) ** 2 + (YY - cy) ** 2) / (2 * s ** 2))
    return norm(w * g(-dx, -dy) / g(-dx, -dy).sum() + (1 - w) * g(dx, dy) / g(dx, dy).sum())


def blur_down(x, k):
    """x float (1, 3, H, W) -> (1, 3, H/4, W/4), same value scale."""
    kt = torch.from_numpy(k).to(x.device, x.dtype)[None, None]
    n, c, h, w = x.shape
    y = F.conv2d(F.pad(x.reshape(n * c, 1, h, w), (11, 12, 11, 12), mode="reflect"), kt)
    return y[:, :, 1::4, 1::4].reshape(n, c, h // 4, w // 4)


def to_f(hr):
    return hr.permute(2, 0, 1)[None].float() / 255.0


def to_u8(x):
    return (x[0].permute(1, 2, 0) * 255.0).round().clamp(0, 255).to(torch.uint8).contiguous()


def lin(c):
    c = c.clamp(0, 1)
    return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def enc(l):
    l = l.clamp(0, 1)
    return torch.where(l <= 0.0031308, l * 12.92, 1.055 * l ** (1 / 2.4) - 0.055)


def mat(x, M):
    return torch.einsum("ij,njhw->nihw", torch.tensor(M, dtype=x.dtype, device=x.device), x)


# ---------------------------------------------------------------- steps on the LR image (float 0..1 in, float 0..1 out)

def s_noise(sigma):
    def f(x, seed):
        g = torch.Generator().manual_seed(seed)
        return x + (torch.randn(x.shape, generator=g) * sigma / 255.0).to(x.device, x.dtype)
    return f


def s_jpeg(q):
    """JPEG at quality q with 4:2:0 chroma sampling (OpenCV / libjpeg)."""
    def f(x, seed):
        bgr = np.ascontiguousarray(to_u8(x).cpu().numpy()[:, :, ::-1])
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(q), cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420])
        assert ok
        rgb = np.ascontiguousarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1])
        return torch.from_numpy(rgb).to(x.device).permute(2, 0, 1)[None].float() / 255.0
    return f


# sRGB (D65) linear -> Adobe RGB (1998) linear
_ADOBE = [[0.71512, 0.28488, 0.0], [0.0, 1.0, 0.0], [0.0, 0.04117, 0.95883]]


def s_adobe():
    """The file holds Adobe RGB (1998) code values (gamma 563/256) and is shown as if it were sRGB."""
    return lambda x, seed: mat(lin(x), _ADOBE).clamp(0, 1) ** (256.0 / 563.0)


_E601 = [[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]]
_D709 = [[1.0, 0.0, 1.5748], [1.0, -0.187324, -0.468124], [1.0, 1.8556, 0.0]]


def s_matrix():
    """RGB encoded to full-range YCbCr with the BT.601 matrix and decoded with the BT.709 matrix."""
    return lambda x, seed: mat(mat(x, _E601), _D709)


def s_wb(gr, gb):
    """White-balance error: red and blue multiplied by gr and gb in linear light, clipped."""
    def f(x, seed):
        return enc(lin(x) * torch.tensor([gr, 1.0, gb], dtype=x.dtype, device=x.device).view(1, 3, 1, 1))
    return f


def s_curve(a):
    """Contrast S-curve on the code values: y = x^a / (x^a + (1 - x)^a)."""
    def f(x, seed):
        x = x.clamp(0, 1)
        return x ** a / (x ** a + (1 - x) ** a)
    return f


def pipe(k, *steps):
    def fn(hr, seed):
        x = blur_down(to_f(hr), k)
        for i, s in enumerate(steps):
            x = s(x.clamp(0, 1) if i else x, seed + i)
        return to_u8(x)
    return fn


def build():
    r = np.random.RandomState(SEED)
    U = lambda a, b: float(r.uniform(a, b))
    P, out = {}, []

    def add(group, tag, desc, k, *steps):
        out.append((f"{group}:{tag}", desc, pipe(k, *steps)))

    # K: kernel only
    s1, ratio, deg = U(2.0, 3.6), U(0.35, 0.7), U(0, 180)
    P["K1"] = dict(s1=s1, s2=s1 * ratio, deg=deg)
    add("K", "aniso", "anisotropic Gaussian kernel", k_aniso(s1, s1 * ratio, deg))
    rad = U(2.5, 4.0)
    P["K2"] = dict(radius=rad)
    add("K", "disk", "defocus disk kernel", k_disk(rad))
    s, dist, deg, w = U(0.9, 1.4), U(4.0, 7.0), U(0, 180), U(0.5, 0.7)
    P["K3"] = dict(s=s, dist=dist, deg=deg, w=w)
    add("K", "ghost", "double-image kernel", k_ghost(s, dist, deg, w))
    # H: blur with noise and / or JPEG
    s, q = U(1.2, 2.4), int(r.randint(35, 61))
    P["H1"] = dict(sigma=s, jpeg=q)
    add("H", "blur_jpeg", "Gaussian blur, JPEG 4:2:0", k_aniso(s, s, 0), s_jpeg(q))
    s, n = U(1.2, 2.4), U(5.0, 12.0)
    P["H2"] = dict(sigma=s, noise=n)
    add("H", "blur_noise", "Gaussian blur, white Gaussian noise", k_aniso(s, s, 0), s_noise(n))
    s1, ratio, deg, n, q = U(1.6, 3.0), U(0.4, 0.8), U(0, 180), U(3.0, 8.0), int(r.randint(45, 71))
    P["H3"] = dict(s1=s1, s2=s1 * ratio, deg=deg, noise=n, jpeg=q)
    add("H", "blur_noise_jpeg", "anisotropic blur, noise, JPEG 4:2:0", k_aniso(s1, s1 * ratio, deg), s_noise(n), s_jpeg(q))
    # O: a colour or tone step after a blur kernel
    s = U(1.6, 2.6)
    P["O1"] = dict(sigma=s)
    add("O", "adobe_as_srgb", "Gaussian blur; Adobe RGB (1998) codes shown as sRGB", k_aniso(s, s, 0), s_adobe())
    s1, ratio, deg = U(1.6, 3.0), U(0.4, 0.8), U(0, 180)
    P["O2"] = dict(s1=s1, s2=s1 * ratio, deg=deg)
    add("O", "matrix_601_709", "anisotropic blur; YCbCr encoded with BT.601, decoded with BT.709", k_aniso(s1, s1 * ratio, deg), s_matrix())
    rad, gr, gb = U(2.0, 3.5), U(0.72, 0.9), U(1.1, 1.3)
    P["O3"] = dict(radius=rad, gain_r=gr, gain_b=gb)
    add("O", "white_balance", "defocus disk; white-balance error in linear light", k_disk(rad), s_wb(gr, gb))
    s, a = U(1.6, 2.6), U(1.3, 1.7)
    P["O4"] = dict(sigma=s, a=a)
    add("O", "s_curve", "Gaussian blur; contrast S-curve on the code values", k_aniso(s, s, 0), s_curve(a))
    return out, P


CONDITIONS, PARAMS = build()

if __name__ == "__main__":
    import json
    print(json.dumps(PARAMS, indent=1))
    hr = torch.from_numpy(np.random.RandomState(0).randint(0, 256, (96, 128, 3)).astype(np.uint8))
    flat = torch.full((96, 128, 3), 128, dtype=torch.uint8)
    for n, d, f in CONDITIONS:
        a, b = f(hr, 5), f(hr, 5)
        print(n, tuple(a.shape), a.dtype, "repeatable", bool(torch.equal(a, b)), "| flat grey 128 ->", f(flat, 1)[12, 16].tolist())
