"""Tools for this task (on the server as /hy-tmp/pilot/shared/resolve.py; import with `import resolve as R`).

Everything here is optional: you may use it, copy and change it, or ignore it. Gradients are switched off.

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
  R.resolve(net, pairs)      closed-form re-solve, in place. pairs: list of (hr, lr) where lr is YOUR model of how the
                             target images were made from an HR image (uint8, a quarter of the size of hr). For each pair
                             the network is run on lr and, as a reference, the original network on R.bicubic(hr). In
                             forward order, the first conv, conv5 of RDB3 of every block and the trunk conv are re-solved
                             by ridge regression so that each block output on lr equals the original block output on
                             bicubic LR; then the last conv is re-solved against hr. Centre crops of 256 x 256 LR pixels.
                             With the 50 fit images it takes about one minute.
  R.save(net, path)          saves net.state_dict() (the format of the deliverable).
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


# ---------------------------------------------------------------- the closed-form re-solve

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


def resolve(net, pairs, lam=1e-2, lam_last=1e-2, crop=256):
    """See the module text. lam, lam_last: ridge strengths relative to the mean diagonal (1e-4 and 1e-2 were used before)."""
    net0 = load()
    xd, xc, ys = [], [], []
    for hr, lr in pairs:
        assert lr.shape[0] * 4 == hr.shape[0] and lr.shape[1] * 4 == hr.shape[1], (hr.shape, lr.shape)
        cl = bicubic(hr)
        h, w = min(crop, lr.shape[0]), min(crop, lr.shape[1])
        y, x = (lr.shape[0] - h) // 2, (lr.shape[1] - w) // 2
        xd.append(to_t(lr[y:y + h, x:x + w])[None])
        xc.append(to_t(cl[y:y + h, x:x + w])[None])
        ys.append(to_t(hr[4 * y:4 * (y + h), 4 * x:4 * (x + w)]))
    conv = net.model[0]                                             # first convolution
    G, B = _new(3, 64)
    for a, c in zip(xd, xc):
        _gram(G, B, a, (net0.model[0](c) - conv(a))[0])
    _add(conv, _solve(G, B, lam))
    sub, sub0 = net.model[1].sub, net0.model[1].sub
    fd, fc = [net.model[0](a) for a in xd], [net0.model[0](c) for c in xc]
    cd, cc = list(fd), list(fc)
    for i in range(23):                                             # block output = x + 0.2 (h + 0.2 conv5(z)): gain 0.04
        conv, box = sub[i].RDB3.conv5[0], {}
        hook = conv.register_forward_hook(lambda mod, inp, out: box.update(z=inp[0]))
        G, B = _new(conv.in_channels, 64)
        for j in range(len(cd)):
            cc[j] = sub0[i](cc[j])
            out = sub[i](cd[j])
            _gram(G, B, box["z"], (cc[j] - out)[0])
        hook.remove()
        _add(conv, _solve(G, B, lam), gain=0.04)
        for j in range(len(cd)):
            cd[j] = sub[i](cd[j])
    conv = sub[23]                                                  # trunk convolution
    G, B = _new(64, 64)
    for j in range(len(cd)):
        _gram(G, B, cd[j], ((fc[j] + sub0[23](cc[j])) - (fd[j] + conv(cd[j])))[0])
    _add(conv, _solve(G, B, lam))
    conv, box = net.model[10], {}                                   # last convolution, against HR
    hook = conv.register_forward_hook(lambda mod, inp, out: box.update(z=inp[0]))
    G, B = _new(conv.in_channels, 3)
    for a, yy in zip(xd, ys):
        out = net(a)[0]
        _gram(G, B, box["z"], yy - out)
    hook.remove()
    _add(conv, _solve(G, B, lam_last))
    return net
