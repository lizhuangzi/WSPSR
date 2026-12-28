"""Tools for this task (on the server as /hy-tmp/pilot/shared/resolve.py; import with `import resolve as R`).

Everything here is optional: you may use it, copy and change it, or ignore it. Gradients are off by default so that
plain use of the network needs little memory; for training use `with torch.enable_grad():` and set requires_grad on the
parameters you want (R.finetune does both).

  net  = R.load()            the network: x (1, 3, h, w) in [0, 1] on the GPU -> (1, 3, 4h, 4w). 23 residual-in-residual
                             dense blocks: net.model[0] first conv; net.model[1].sub[0..22] the blocks, each with RDB1..3,
                             each RDB with conv1..conv5 (convK[0] is the Conv2d); net.model[1].sub[23] trunk conv;
                             net.model[3], net.model[6] upsampling convs; net.model[8] HR conv; net.model[10] last conv.
  hrs  = R.fit_hr()          50 generic high-resolution images, uint8 RGB (H, W, 3), sides multiples of 4. They are NOT
                             the scenes of the target images.
  lrs  = R.targets()         the 20 low-resolution images of this task, uint8 RGB.
  lr   = R.bicubic(hr)       the x4 downscaling the network was trained for (bicubic with antialiasing), uint8.
  x    = R.to_t(img)         uint8 (H, W, 3) -> float (3, H, W) in [0, 1] on the GPU;  R.to_img(x) is the inverse.
  db   = R.psnr_y(sr, hr)    PSNR on the luminance channel, 4-pixel border removed; sr, hr float (3, H, W) in [0, 1].
  Primitives for a least-squares solve of one 3 x 3 convolution (zero padding 1), if you want one:
  G, B = R._new(c_in, c_out)             empty normal equations
  R._gram(G, B, z, target)               adds one image: z (1, c_in, H, W) the input of the convolution, target (c_out, H, W)
                                         what its output should be MINUS what it is now (the solve gives an update)
  sol = R._solve(G, B, lam)              ridge solution, lam relative to the mean diagonal
  R._add(conv, sol, gain=1.0)            adds the update to conv.weight and conv.bias (divided by gain)
  Inputs and outputs of any layer: torch forward hooks (register_forward_hook). You may also write weights directly.
  info = R.finetune(net, pairs, steps, lr=3e-4, names=None, seed=0)
                             the fixed fine-tuning recipe, changes net in place: pairs = list of (hr, lr) uint8 images, each
                             drawn with the same probability; 16 random 64 x 64 LR patches per step, no flips, Adam, L1,
                             gradient norm clipped at 1.0, cosine decay of lr to 1%; names = parameter names to train (None =
                             all). About 0.55 s per step for all parameters. Prints the loss now and then.
  R.save(net, path)          saves net.state_dict() (the format of the deliverable).
  R.profile(imgs)            statistics of a list of uint8 RGB images that do not depend much on the scene: shape of the
                             luminance spectrum, chroma against luminance detail, correlation of fine detail between
                             colour channels, 2 x 2 pixel-phase pattern per channel, value range and levels used, fine
                             noise, skew of fine detail, detail in bright against dark areas, direction of detail. Returns {name: array with one value per image}.
  R.compare(degrade, n=20)   prints, for every statistic, the 20 target images, a function degrade(hr) of yours (uint8 HR, sides multiples of 8 -> uint8 LR) applied to n generic HR
                             images, and plain bicubic, with z = difference of means in standard errors; returns
                             (mean |z| of your model, mean |z| of bicubic). Different scenes, so |z| below about 2 is
                             no evidence of a difference. A model can match all of this and still be wrong, and a
                             statistic can be off for a reason that does not matter; it is a check, not a proof.
"""
import glob, os
import cv2
import numpy as np
import torch
import torch.nn.functional as F

SHARED, DEV = "/hy-tmp/pilot/shared", "cuda"
torch.set_grad_enabled(False)


def load():
    import spandrel
    m = spandrel.ModelLoader().load_from_file(os.path.join(SHARED, "model.pth")).model.to(DEV).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _rgb(path):
    return np.ascontiguousarray(cv2.imread(path, cv2.IMREAD_COLOR)[:, :, ::-1])


def fit_hr(n=50):
    out = []
    for p in sorted(glob.glob(os.path.join(SHARED, "fit_hr", "*.png")))[:n]:
        a = _rgb(p)
        out.append(np.ascontiguousarray(a[:a.shape[0] // 4 * 4, :a.shape[1] // 4 * 4]))
    return out


def targets(folder="target_lr"):
    return [_rgb(p) for p in sorted(glob.glob(os.path.join(folder, "*.png")))]


def to_t(img):
    return torch.from_numpy(np.ascontiguousarray(img)).to(DEV).permute(2, 0, 1).float() / 255.0


def to_img(x):
    return (x.clamp(0, 1) * 255).round().permute(1, 2, 0).cpu().numpy().astype(np.uint8)


def _cubic(x):
    ax = np.abs(x)
    return (1.5 * ax ** 3 - 2.5 * ax ** 2 + 1) * (ax <= 1) + (-0.5 * ax ** 3 + 2.5 * ax ** 2 - 4 * ax + 2) * ((ax > 1) & (ax <= 2))


def _resize_matrix(n_in, scale):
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


def bicubic(hr, s=4):
    mh, mw = (torch.from_numpy(_resize_matrix(n, 1.0 / s)).to(DEV) for n in hr.shape[:2])
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(DEV).permute(2, 0, 1).double()
    return (mh @ x @ mw.T).round().clamp(0, 255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)


def psnr_y(sr, hr, border=4):
    w = torch.tensor([65.481, 128.553, 24.966], dtype=torch.float64, device=sr.device).view(3, 1, 1)
    y = lambda x: (x.double() * w).sum(0) + 16.0
    d = (y(torch.round(sr.clamp(0, 1) * 255) / 255) - y(hr))[border:-border, border:-border]
    return float(10 * torch.log10(255.0 ** 2 / (d ** 2).mean()))


def save(net, path):
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, path)


def finetune(net, pairs, steps, lr=3e-4, names=None, seed=0):
    import time
    P, BATCH = 64, 16
    L = [torch.from_numpy(np.ascontiguousarray(l)).to(DEV).permute(2, 0, 1) for _, l in pairs]
    H = [torch.from_numpy(np.ascontiguousarray(h)).to(DEV).permute(2, 0, 1) for h, _ in pairs]
    assert all(h.shape[1] == 4 * l.shape[1] and h.shape[2] == 4 * l.shape[2] for h, l in zip(H, L)), "HR must be 4 x LR"
    ps = [p for n, p in net.named_parameters() if names is None or n in names]
    for p in ps:
        p.requires_grad_(True)
    opt, rng, t0, last = torch.optim.Adam(ps, lr=lr), np.random.RandomState(seed), time.time(), []
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr * (0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * (step - 1) / steps)))
        xs, ys = [], []
        for _ in range(BATCH):
            i = rng.randint(len(L))
            y, x = rng.randint(L[i].shape[1] - P + 1), rng.randint(L[i].shape[2] - P + 1)
            xs.append(L[i][:, y:y + P, x:x + P]), ys.append(H[i][:, 4 * y:4 * (y + P), 4 * x:4 * (x + P)])
        X, Y = torch.stack(xs).float() / 255, torch.stack(ys).float() / 255
        with torch.enable_grad():
            loss = (net(X) - Y).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        last.append(loss.detach())
        if step % 200 == 0 or step == steps:
            print(f"step {step}/{steps} loss {float(torch.stack(last[-200:]).mean()):.5f} {time.time() - t0:.0f} s", flush=True)
    opt.zero_grad(set_to_none=True)
    for p in ps:
        p.requires_grad_(False)
    return dict(steps=steps, seconds=time.time() - t0)


# ---------------------------------------------------------------- least-squares primitives

def _gram(G, B, z, R):
    """Normal equations of a 3x3 convolution (zero padding 1) from input z (1, C, H, W) to target R (O, H, W)."""
    c = z.shape[1]
    zp, H = F.pad(z, (1, 1, 1, 1)), z.shape[2]
    step = max(1, 20_000_000 // (c * 9 * z.shape[3]))
    for r0 in range(0, H, step):
        r1 = min(H, r0 + step)
        Z = F.unfold(zp[:, :, r0:r1 + 2], 3)[0].T
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=DEV)], 1)
        G += (Z.T @ Z).double()
        B += (Z.T @ R[:, r0:r1].reshape(len(R), -1).T).double()


def _new(c, o):
    n = c * 9 + 1
    return torch.zeros(n, n, dtype=torch.float64, device=DEV), torch.zeros(n, o, dtype=torch.float64, device=DEV)


def _solve(G, B, lam):
    n = len(G) - 1
    reg = torch.full((n + 1,), float(lam * G.diagonal()[:n].mean()), dtype=torch.float64, device=DEV)
    reg[-1] = 0.0
    return torch.linalg.solve(G + torch.diag(reg), B)


def _add(conv, sol, gain=1.0):
    o = sol.shape[1]
    conv.weight.data += (sol[:-1].T.reshape(o, -1, 3, 3) / gain).float()
    conv.bias.data += (sol[-1] / gain).float()


# ---------------------------------------------------------------- statistics of unpaired images

def _one(img, crop=256):
    x = to_t(img)
    h, w = min(crop, x.shape[1] // 2 * 2), min(crop, x.shape[2] // 2 * 2)
    y0, x0 = (x.shape[1] - h) // 2, (x.shape[2] - w) // 2
    c = x[:, y0:y0 + h, x0:x0 + w].double()
    Y = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
    Cb, Cr = 0.564 * (c[2] - Y), 0.713 * (c[0] - Y)
    win = torch.hann_window(h, dtype=torch.float64, device=DEV)[:, None] * torch.hann_window(w, dtype=torch.float64, device=DEV)[None]
    fy, fx = torch.fft.fftfreq(h, device=DEV)[:, None].double(), torch.fft.fftfreq(w, device=DEV)[None].double()
    r = torch.sqrt(fy ** 2 + fx ** 2)
    P = lambda a: torch.fft.fft2((a - a.mean()) * win).abs() ** 2
    band = lambda p, lo, hi: float(torch.log10(p[(r >= lo) & (r < hi)].mean() + 1e-20))
    py, pc = P(Y), P(Cb) + P(Cr)
    out, base = {}, band(py, 0.02, 0.08)
    for k, (lo, hi) in enumerate([(0.08, 0.16), (0.16, 0.24), (0.24, 0.32), (0.32, 0.40), (0.40, 0.50), (0.50, 0.71)]):
        out[f"lum_spectrum_{k + 1}"] = band(py, lo, hi) - base
    out["chroma_mid_vs_lum"] = band(pc, 0.08, 0.25) - band(py, 0.08, 0.25)
    out["chroma_high_vs_lum"] = band(pc, 0.25, 0.71) - band(py, 0.25, 0.71)
    out["detail_horiz_vs_vert"] = float(torch.log10(py[(fx.abs() > 0.3).expand_as(py) & (fy.abs() < 0.1).expand_as(py)].mean() + 1e-20)
                                        - torch.log10(py[(fy.abs() > 0.3).expand_as(py) & (fx.abs() < 0.1).expand_as(py)].mean() + 1e-20))
    hp = c - F.avg_pool2d(F.pad(c[None], (1, 1, 1, 1), mode="reflect"), 3, 1)[0]
    cor = lambda a, b: float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std() + 1e-12))
    out["fine_corr_red_green"], out["fine_corr_green_blue"] = cor(hp[0], hp[1]), cor(hp[1], hp[2])
    for j, name in enumerate(("red", "green", "blue")):
        e = torch.stack([(hp[j, a::2, b::2] ** 2).mean() for a in (0, 1) for b in (0, 1)])
        out[f"phase2_{name}"] = float(torch.log10(e.max() / (e.min() + 1e-20)))
    hy = 0.299 * hp[0] + 0.587 * hp[1] + 0.114 * hp[2]
    out["fine_noise"] = float(hy.abs().median() * 1.4826 * 255)
    out["fine_kurtosis"] = float(((hy - hy.mean()) ** 4).mean() / (hy.var() ** 2 + 1e-20))
    out["fine_skew"] = float(((hy - hy.mean()) ** 3).mean() / (hy.var() ** 1.5 + 1e-20))
    lm = Y - (0.299 * hp[0] + 0.587 * hp[1] + 0.114 * hp[2])
    med = lm.median()
    out["fine_bright_vs_dark"] = float(torch.log10((hy[lm > med] ** 2).mean() / ((hy[lm <= med] ** 2).mean() + 1e-20)))
    full = torch.from_numpy(np.ascontiguousarray(img)).to(DEV)
    out["levels_used"] = float(np.mean([len(torch.unique(full[..., j])) for j in range(3)])) / 256
    q = torch.quantile(full.float().flatten()[::7], torch.tensor([0.001, 0.999], device=DEV))
    out["value_low"], out["value_high"] = float(q[0]), float(q[1])
    out["chroma_spread"] = float(torch.sqrt(Cb.var() + Cr.var()) * 255)
    return out


def profile(imgs):
    rows = [_one(a) for a in imgs]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def compare(degrade, n=20):
    hrs = [np.ascontiguousarray(h[:h.shape[0] // 8 * 8, :h.shape[1] // 8 * 8]) for h in fit_hr()[:n]]
    t, c, b = profile(targets()), profile([degrade(h) for h in hrs]), profile([bicubic(h) for h in hrs])
    z = lambda a, r: (a.mean() - r.mean()) / np.sqrt(a.var(ddof=1) / len(a) + r.var(ddof=1) / len(r) + 1e-12)
    print(f"{'statistic':24s}{'target':>10s}{'model':>10s}{'bicubic':>10s}{'z model':>9s}{'z bicub':>9s}")
    zc, zb = [], []
    for k in t:
        zc.append(z(c[k], t[k])), zb.append(z(b[k], t[k]))
        print(f"{k:24s}{t[k].mean():10.3f}{c[k].mean():10.3f}{b[k].mean():10.3f}{zc[-1]:9.1f}{zb[-1]:9.1f}")
    mc, mb = float(np.mean(np.abs(zc))), float(np.mean(np.abs(zb)))
    print(f"mean |z|: model {mc:.2f}, bicubic {mb:.2f}")
    return mc, mb

