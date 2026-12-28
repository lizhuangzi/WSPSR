"""Shared code for the super-resolution pilot (protocol_log.md, "Super-resolution pilot", 2026-11-20).

Two public x4 models (SwinIR-M classical DF2K, RRDB PSNR), loaded with spandrel. Images are RGB in [0, 1].
Conditions: CLEAN (packaged bicubic LR), NOAA (LR rebuilt with OpenCV INTER_CUBIC, no antialiasing),
JPEG (packaged LR stored as JPEG quality 80). Metric: PSNR / SSIM on the Y channel, 4 border pixels cropped.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
import cv2

STORE = os.path.join(os.environ.get("IQA_STORE", "/hy-tmp/iqa_edit"), "sr")
DATA = os.path.join(STORE, "data")
WDIR = os.path.join(STORE, "w")
OUT = os.environ.get("SR_OUT", "/hy-tmp/proj/results/sr_pilot")
DEV = "cuda"
S = 4
CONDS = ["CLEAN", "NOAA", "JPEG"]
LAMS = [1e-4, 1e-2, 1.0, 1e2]

MODELS = {
    "swinir": dict(file="swinir_m_x4.pth", last="conv_last", pre="conv_before_upsample",
                   groups=[f"layers.{i}" for i in range(6)]),
    "rrdb": dict(file="rrdb_psnr_x4.pth", last="model.10", pre="model.1.sub.23",
                 groups=[f"model.1.sub.{i}" for i in (3, 7, 11, 15, 19)]),
}
SPLITS = {"fit": range(801, 851), "select": range(851, 881), "dev": range(881, 901)}


def load_model(name):
    import spandrel
    d = spandrel.ModelLoader().load_from_file(os.path.join(WDIR, MODELS[name]["file"]))
    m = d.model.to(DEV).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def mod(m, name):
    return dict(m.named_modules())[name]


def pairs(setname):
    """List of (image id, HR path, LR path)."""
    if setname in SPLITS:
        return [(f"{i:04d}", os.path.join(DATA, "DIV2K_valid_HR", f"{i:04d}.png"),
                 os.path.join(DATA, "DIV2K_valid_LR_bicubic", "X4", f"{i:04d}x4.png")) for i in SPLITS[setname]]
    names = sorted(os.listdir(os.path.join(DATA, f"{setname}_HR")))
    return [(os.path.splitext(n)[0], os.path.join(DATA, f"{setname}_HR", n),
             os.path.join(DATA, f"{setname}_LR_x4", n)) for n in names]


def _rgb(path):
    return cv2.imread(path, cv2.IMREAD_COLOR)[:, :, ::-1]


def _cubic(x):
    ax = np.abs(x)
    return (1.5 * ax ** 3 - 2.5 * ax ** 2 + 1) * (ax <= 1) + (-0.5 * ax ** 3 + 2.5 * ax ** 2 - 4 * ax + 2) * ((ax > 1) & (ax <= 2))


def _resize_matrix(n_in, scale):
    """Dense (n_out, n_in) matrix of MATLAB imresize, bicubic with antialiasing, symmetric boundary."""
    n_out = int(np.ceil(n_in * scale))
    kw = 4.0 / scale
    u = np.arange(1, n_out + 1) / scale + 0.5 * (1 - 1 / scale)
    left = np.floor(u - kw / 2)
    idx = left[:, None] + np.arange(int(np.ceil(kw)) + 2)[None]
    wgt = scale * _cubic(scale * (u[:, None] - idx))
    wgt /= wgt.sum(1, keepdims=True)
    idx = idx.astype(int) - 1
    idx = np.where(idx < 0, -idx - 1, idx)
    idx = np.where(idx >= n_in, 2 * n_in - 1 - idx, idx)
    M = np.zeros((n_out, n_in))
    np.add.at(M, (np.repeat(np.arange(n_out), idx.shape[1]), idx.ravel()), wgt.ravel())
    return M


def matlab_down(hr, s=S):
    """uint8 HWC -> uint8 HWC, bicubic downscaling by s as MATLAB imresize does it (rows first, then columns)."""
    a = np.einsum("oh,hwc->owc", _resize_matrix(hr.shape[0], 1.0 / s), hr.astype(np.float64))
    a = np.einsum("ow,hwc->hoc", _resize_matrix(hr.shape[1], 1.0 / s), a)
    return np.clip(np.round(a), 0, 255).astype(np.uint8)


def load_pair(hr_path, lr_path, cond="CLEAN"):
    """uint8 RGB arrays (HR cropped to 4x the LR size, LR under the condition)."""
    hr, lr = _rgb(hr_path), _rgb(lr_path)
    h, w = lr.shape[:2]
    assert hr.shape[0] >= h * S and hr.shape[1] >= w * S, (hr_path, hr.shape, lr.shape)
    hr = np.ascontiguousarray(hr[:h * S, :w * S])
    if "Set14_LR" in lr_path:
        # The packaged Set14 LR files were made from HR images that were not cropped to a multiple of 4 (four
        # images are misaligned), so the LR is rebuilt from the cropped HR (protocol_log.md, 2026-11-20).
        lr = matlab_down(hr)
    if cond == "NOAA":
        lr = cv2.resize(hr, (w, h), interpolation=cv2.INTER_CUBIC)
    elif cond == "JPEG":
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(lr[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 80])
        lr = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
    else:
        assert cond == "CLEAN"
    return hr, np.ascontiguousarray(lr)


def t(img):
    """uint8 HWC -> float CHW in [0, 1] on the device."""
    return torch.from_numpy(img).to(DEV).permute(2, 0, 1).float() / 255.0


_YW = torch.tensor([65.481, 128.553, 24.966], dtype=torch.float64)


def to_y(x):
    """(..., 3, H, W) in [0, 1] -> Y on the 0..255 scale, float64 (not rounded)."""
    return (x.double() * _YW.to(x.device).view(3, 1, 1)).sum(-3) + 16.0


def psnr_y(sr, hr, border=S, quant=True):
    """sr, hr: (..., 3, H, W) in [0, 1]. Returns PSNR per leading index. quant: round sr to 8 bits first."""
    sr = sr.clamp(0, 1)
    if quant:
        sr = torch.round(sr * 255.0) / 255.0
    d = (to_y(sr) - to_y(hr))[..., border:-border, border:-border]
    return 10.0 * torch.log10(255.0 ** 2 / (d ** 2).mean((-1, -2)))


_G = None


def ssim_y(sr, hr, border=S):
    """Gaussian 11x11, sigma 1.5, valid region, Y channel on the 0..255 scale, after 8-bit rounding."""
    global _G
    if _G is None:
        g = cv2.getGaussianKernel(11, 1.5)
        _G = torch.from_numpy(g @ g.T).double().to(DEV).view(1, 1, 11, 11)
    sr = torch.round(sr.clamp(0, 1) * 255.0) / 255.0
    a = to_y(sr)[border:-border, border:-border][None, None]
    b = to_y(hr)[border:-border, border:-border][None, None]
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1, mu2 = F.conv2d(a, _G), F.conv2d(b, _G)
    s1 = F.conv2d(a * a, _G) - mu1 ** 2
    s2 = F.conv2d(b * b, _G) - mu2 ** 2
    s12 = F.conv2d(a * b, _G) - mu1 * mu2
    return (((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s1 + s2 + c2))).mean().item()


class Capture:
    """Records the input and output of the last convolution during one forward pass."""

    def __init__(self, m, name):
        self.conv = mod(m, MODELS[name]["last"])
        self.h = self.conv.register_forward_hook(self._hook)
        self.inp = self.out = None

    def _hook(self, module, inp, out):
        self.inp, self.out = inp[0], out

    def close(self):
        self.h.remove()


def _vec(v, x):
    """Broadcast a per-channel factor ((C,) or (B, C)) to a conv map (B, C, H, W) or a token map (B, L, C)."""
    if x.dim() == 4:
        return v.view(-1, v.shape[-1], 1, 1) if v.dim() == 2 else v.view(1, -1, 1, 1)
    return v.view(-1, 1, v.shape[-1]) if v.dim() == 2 else v.view(1, 1, -1)


def apply_edit(m, name, edit):
    """edit: {site: {channel: factor}}; site is "last_in" (input of the last convolution) or a module name whose
    output channels are scaled. Returns the hook handles (call .remove() on each to undo)."""
    hs = []
    for site, ch in edit.items():
        is_in = site == "last_in"
        target = mod(m, MODELS[name]["last"] if is_in else site)
        n = target.in_channels if is_in else None

        def make(ch=ch, n=n, is_in=is_in):
            def build(x):
                c = x.shape[1] if x.dim() == 4 else x.shape[-1]
                v = torch.ones(c, device=x.device, dtype=x.dtype)
                for k, f in ch.items():
                    v[int(k)] = float(f)
                return _vec(v, x)
            if is_in:
                return lambda module, inp: (inp[0] * build(inp[0]),)
            return lambda module, inp, out: out * build(out)
        hs.append(target.register_forward_pre_hook(make()) if is_in else target.register_forward_hook(make()))
    return hs


@torch.no_grad()
def run(m, lr):
    return m(lr[None])[0]


@torch.no_grad()
def run_selfens(m, lr):
    acc = 0
    for k in range(8):
        x = lr.flip(-1) if k >= 4 else lr
        x = torch.rot90(x, k % 4, (-2, -1))
        y = torch.rot90(m(x[None])[0], -(k % 4), (-2, -1))
        acc = acc + (y.flip(-1) if k >= 4 else y)
    return acc / 8
