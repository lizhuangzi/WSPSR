"""SR blur kernels, small experiment (protocol_log.md, "SR blur kernels, small experiment", 2026-12-04). RRDB x4 only.

  python sr_blur_small.py check     alignment, staged-forward and edit self-tests (DIV2K fit images only)
  python sr_blur_small.py gate      clean BSD100 / Urban100 against the recorded values; correction filter on Set14
  python sr_blur_small.py run       4 cells: fit on fit, choose on select, then score dev-test, BSD100, Urban100 once

Closed form only: no gradients are used anywhere.
"""
import csv, json, os, sys, time, zlib
import numpy as np
import torch
import torch.nn.functional as F
import sr_common as C

OUT = os.environ.get("SRB_OUT", "/hy-tmp/proj/results/sr_blur")
CELLS = {"narrow_N0": (0.6, 0), "narrow_N5": (0.6, 5), "wide_N0": (2.8, 0), "wide_N5": (2.8, 5)}
EPS = [1e-14, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]      # finer than planned, see the note of 2026-12-04
LSF_LAM = [1e-8, 1e-6, 1e-4, 1e-2]
W3_LAM = [1e-4, 1e-2]
FK, CROP = 15, 256
torch.set_grad_enabled(False)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- degradation

def gauss_matrix(n, sigma):
    """(n/4, n): row i is a normalised Gaussian on the HR axis centred at 4i + 1.5 (the bicubic LR grid), symmetric border."""
    r = int(np.ceil(4 * sigma)) + 2
    M = np.zeros((n // 4, n))
    for i in range(n // 4):
        c = 4 * i + 1.5
        u = np.arange(int(c) - r, int(c) + r + 2)
        w = np.exp(-(u - c) ** 2 / (2 * sigma ** 2))
        w /= w.sum()
        u = np.where(u < 0, -u - 1, u)
        u = np.where(u >= n, 2 * n - 1 - u, u)
        np.add.at(M[i], u, w)
    return M


def degrade(hr, sigma, noise, name, rounded=True):
    a = np.einsum("oh,hwc->owc", gauss_matrix(hr.shape[0], sigma), hr.astype(np.float64))
    a = np.einsum("ow,hwc->hoc", gauss_matrix(hr.shape[1], sigma), a)
    if noise:
        a = a + np.random.RandomState(zlib.crc32(name.encode()) & 0x7FFFFFFF).randn(*a.shape) * noise
    return np.clip(np.round(a), 0, 255).astype(np.uint8) if rounded else a      # unrounded: only for the gate


def load_set(s):
    """[(id, HR uint8, bicubic LR uint8)]"""
    if s == "BSD100":
        d, out = os.path.join(C.DATA, "BSD100_HR"), []
        for n in sorted(os.listdir(d)):
            hr = C._rgb(os.path.join(d, n))
            hr = np.ascontiguousarray(hr[:hr.shape[0] // 4 * 4, :hr.shape[1] // 4 * 4])
            out.append((os.path.splitext(n)[0], hr, C.matlab_down(hr)))
        return out
    return [(iid, *C.load_pair(hp, lp)) for iid, hp, lp in C.pairs(s)]


def degraded(data, s, sigma, noise, rounded=True):
    return [(iid, hr, degrade(hr, sigma, noise, f"{s}/{iid}", rounded)) for iid, hr, _ in data]


# ---------------------------------------------------------------- input filters

def autocorr(k1, k2):
    """Samples at multiples of 4 of the correlation of two symmetric kernels given on offsets n - 1.5, as {shift: value}."""
    full = np.convolve(k1, k2)                  # both symmetric about the same half-integer centre: centre of `full` = 0 shift
    c = (len(full) - 1) // 2
    m = c // 4
    return {j: full[c + 4 * j] for j in range(-m, m + 1) if 0 <= c + 4 * j < len(full)}


def correction_filter(sigma, eps, N=64):
    """Eq. 11 of arXiv 1912.00157 for separable kernels, on an N x N LR grid; returned as an odd (N-1)^2 filter with sum 1."""
    n = np.arange(-30, 34)                      # symmetric about 1.5
    kb = C._cubic((n - 1.5) / 4.0)
    kg = np.exp(-(n - 1.5) ** 2 / (2 * sigma ** 2))
    kb, kg = kb / kb.sum(), kg / kg.sum()

    def spec(k1, k2):
        v = np.zeros(N)
        for j, x in autocorr(k1, k2).items():
            v[j % N] += x
        return np.fft.fft(v).real
    Fn, Fd = np.outer(spec(kb, kb), spec(kb, kb)), np.outer(spec(kg, kb), spec(kg, kb))
    h = np.fft.fftshift(np.fft.ifft2(Fn * Fd / (Fd ** 2 + eps)).real)[1:, 1:]
    return torch.from_numpy(h / h.sum()).float().to(C.DEV)


def pad_sym(x, p):
    """Symmetric padding (edge pixel repeated), as in the degradation."""
    for d in (-1, -2):
        n = x.shape[d]
        i = torch.arange(-p, n + p, device=x.device) % (2 * n)
        x = x.index_select(d, torch.where(i >= n, 2 * n - 1 - i, i))
    return x


class Filt:
    """Per-channel LR filter: kernel (K, K) or (3, K, K) plus a bias per channel."""

    def __init__(self, k, b=None):
        self.k = k if k.dim() == 3 else k[None].repeat(3, 1, 1)
        self.b = torch.zeros(3, device=C.DEV) if b is None else b

    def __call__(self, x):
        K = self.k.shape[-1]
        return F.conv2d(pad_sym(x, K // 2), self.k[:, None], groups=3) + self.b.view(1, 3, 1, 1)


IDENT = lambda x: x


def lsf_gram(deg, clean):
    Gs = [torch.zeros(FK * FK + 1, FK * FK + 1, dtype=torch.float64, device=C.DEV) for _ in range(3)]
    Bs = [torch.zeros(FK * FK + 1, dtype=torch.float64, device=C.DEV) for _ in range(3)]
    for (_, _, lr), (_, _, cl) in zip(deg, clean):
        x, y = pad_sym(C.t(lr)[None], FK // 2).double(), C.t(cl).double()
        for c in range(3):
            Z = F.unfold(x[:, c:c + 1], FK)[0].T
            Z = torch.cat([Z, torch.ones(len(Z), 1, device=C.DEV, dtype=Z.dtype)], 1)
            Gs[c] += Z.T @ Z
            Bs[c] += Z.T @ y[c].reshape(-1)
    return Gs, Bs


def solve(G, B, lam, scale=None):
    n = len(G) - 1
    reg = torch.full((n + 1,), float(lam * G.diagonal()[:n].mean()), dtype=torch.float64, device=G.device)
    reg[-1] = 0.0
    return torch.linalg.solve(G + torch.diag(reg), B)


def lsf(Gs, Bs, lam):
    """Ridge toward the identity filter: the correction to the identity is what is penalised."""
    ks, bs = [], []
    e = torch.zeros(FK * FK + 1, dtype=torch.float64, device=C.DEV)
    e[FK * FK // 2] = 1.0
    for G, B in zip(Gs, Bs):
        s = e + solve(G, B - G @ e, lam)
        ks.append(s[:-1].view(FK, FK).float())
        bs.append(s[-1].float())
    return Filt(torch.stack(ks), torch.stack(bs))


# ---------------------------------------------------------------- scoring

def scores(m, pre, data, ssim=False):
    r = []
    for iid, hr, lr in data:
        out, h = m(pre(C.t(lr)[None]))[0], C.t(hr)
        r.append((C.psnr_y(out, h).item(), C.ssim_y(out, h) if ssim else 0.0))
    return np.array(r)


# ---------------------------------------------------------------- closed-form weight edits

def conv_gram(G, B, z, R):
    """Adds the normal equations of a 3x3 convolution (zero padding 1) from input z (1, C, H, W) to target R (O, H, W)."""
    c = z.shape[1]
    zp, H = F.pad(z, (1, 1, 1, 1)), z.shape[2]
    step = max(1, 20_000_000 // (c * 9 * z.shape[3]))
    for r0 in range(0, H, step):
        r1 = min(H, r0 + step)
        Z = F.unfold(zp[:, :, r0:r1 + 2], 3)[0].T
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=C.DEV)], 1)
        G += (Z.T @ Z).double()
        B += (Z.T @ R[:, r0:r1].reshape(len(R), -1).T).double()


def new_gram(c, o):
    n = c * 9 + 1
    return torch.zeros(n, n, dtype=torch.float64, device=C.DEV), torch.zeros(n, o, dtype=torch.float64, device=C.DEV)


def add_to(conv, sol, gain=1.0):
    o = sol.shape[1]
    conv.weight.data += (sol[:-1].T.reshape(o, -1, 3, 3) / gain).float()
    conv.bias.data += (sol[-1] / gain).float()


def crop_pair(iid, hr, lr):
    h, w = min(CROP, lr.shape[0]), min(CROP, lr.shape[1])
    y, x = (lr.shape[0] - h) // 2, (lr.shape[1] - w) // 2
    return hr[y * 4:(y + h) * 4, x * 4:(x + w) * 4], lr[y:y + h, x:x + w], (y, x, h, w)


def fit_inputs(pre, deg, clean):
    """Filtered degraded LR crops, clean LR crops, HR crops. The filter runs on the whole image, then the crop is taken."""
    xd, xc, ys = [], [], []
    for (iid, hr, lr), (_, _, cl) in zip(deg, clean):
        h, _, (y, x, a, b) = crop_pair(iid, hr, lr)
        xd.append(pre(C.t(lr)[None])[:, :, y:y + a, x:x + b])
        xc.append(C.t(np.ascontiguousarray(cl[y:y + a, x:x + b]))[None])
        ys.append(C.t(np.ascontiguousarray(h)))
    return xd, xc, ys


def w1(m, xd, ys, pre, sel):
    """Refit of the last convolution to HR; lambda by PSNR on select."""
    cap = C.Capture(m, "rrdb")
    conv = cap.conv
    G, B = new_gram(conv.in_channels, 3)
    for x, y in zip(xd, ys):
        out = m(x)[0]
        conv_gram(G, B, cap.inp, y - out)
    cap.close()
    w0, b0 = conv.weight.data.clone(), conv.bias.data.clone()
    best = (-1e9, None)
    for lam in C.LAMS:
        conv.weight.data, conv.bias.data = w0.clone(), b0.clone()
        add_to(conv, solve(G, B, lam))
        v = scores(m, pre, sel)[:, 0].mean()
        if v > best[0]:
            best = (v, lam)
    conv.weight.data, conv.bias.data = w0.clone(), b0.clone()
    add_to(conv, solve(G, B, best[1]))
    return best


def match_first(m, m0, xd, xc, lam):
    conv, G, B = m.model[0], None, None
    G, B = new_gram(3, 64)
    for x, c in zip(xd, xc):
        conv_gram(G, B, x, (m0.model[0](c) - conv(x))[0])
    add_to(conv, solve(G, B, lam))


def match_all(m, m0, xd, xc, lam):
    """W3 without the last step: first convolution, conv5 of the third dense block of every RRDB block, trunk convolution.
    In forward order, each fitted with the earlier edits in place, so that the block output equals the original network's
    block output on bicubic LR. The block output is x + 0.2 (h + 0.2 conv5(z)), hence the factor 0.04."""
    match_first(m, m0, xd, xc, lam)
    sub, sub0 = m.model[1].sub, m0.model[1].sub
    fd, fc = [m.model[0](x) for x in xd], [m0.model[0](x) for x in xc]
    cd, cc = list(fd), list(fc)
    for i in range(23):
        conv = sub[i].RDB3.conv5[0]
        box = {}
        h = conv.register_forward_hook(lambda mod, inp, out: box.update(z=inp[0]))
        G, B = new_gram(conv.in_channels, 64)
        for j in range(len(cd)):
            cc[j] = sub0[i](cc[j])
            conv_gram(G, B, box_z(sub[i], cd[j], box), (cc[j] - box["out"])[0])
        h.remove()
        add_to(conv, solve(G, B, lam), gain=0.04)
        for j in range(len(cd)):
            cd[j] = sub[i](cd[j])
    conv = sub[23]
    G, B = new_gram(64, 64)
    for j in range(len(cd)):
        conv_gram(G, B, cd[j], ((fc[j] + sub0[23](cc[j])) - (fd[j] + conv(cd[j])))[0])
    add_to(conv, solve(G, B, lam))


def box_z(block, x, box):
    box["out"] = block(x)
    return box["z"]


# ---------------------------------------------------------------- stages

def check():
    ramp = np.repeat(np.repeat(np.arange(160)[None, :, None], 160, 0), 3, 2).astype(np.float64)
    M = C._resize_matrix(160, 0.25)
    for s in (0.6, 2.8):
        g = gauss_matrix(160, s)
        assert np.abs(g.sum(1) - 1).max() < 1e-12
        d = (g @ ramp[0, :, 0] - M @ ramp[0, :, 0])[5:-5]
        log(f"ramp: Gaussian {s} against bicubic LR position, max difference {np.abs(d).max():.2e} HR pixels")
        assert np.abs(d).max() < 1e-6
    m, m0 = C.load_model("rrdb"), C.load_model("rrdb")
    clean = load_set("fit")[:3]
    x = C.t(clean[0][2])[None][:, :, :64, :64]
    f = m.model[0](x)
    cur = f
    for i in range(24):
        cur = m.model[1].sub[i](cur)
    y = f + cur
    for i in range(2, 11):
        y = m.model[i](y)
    log("staged forward difference", (y - m(x)).abs().max().item())
    assert (y - m(x)).abs().max().item() < 1e-5
    # with clean LR as "degraded" LR every activation edit must be (near) zero
    xd, xc, ys = fit_inputs(IDENT, clean, clean)
    match_all(m, m0, xd, xc, 1e-4)
    dmax = max((a - b).abs().max().item() for a, b in zip(m.state_dict().values(), m0.state_dict().values()))
    log("edit on identical inputs, largest weight change", dmax)
    assert dmax < 1e-3
    # a degraded toy fit must bring the trunk output closer to the original one
    m = C.load_model("rrdb")
    deg = degraded(clean, "fit", 2.8, 0)
    xd, xc, ys = fit_inputs(IDENT, deg, clean)
    feat = lambda net, a: net.model[1](net.model[0](a))
    e0 = np.mean([((feat(m, a) - feat(m0, b)) ** 2).mean().item() for a, b in zip(xd, xc)])
    p0 = scores(m, IDENT, deg)[:, 0].mean()
    match_all(m, m0, xd, xc, 1e-4)
    e1 = np.mean([((feat(m, a) - feat(m0, b)) ** 2).mean().item() for a, b in zip(xd, xc)])
    log(f"toy fit on 3 fit images (sigma 2.8, in-sample): trunk error {e0:.4e} -> {e1:.4e}, PSNR {p0:.3f} -> {scores(m, IDENT, deg)[:, 0].mean():.3f}")
    assert e1 < e0
    log("max GPU memory GB", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
    log("CHECK PASS")


def best_cf(m, sigma, sel):
    r = {e: scores(m, Filt(correction_filter(sigma, e)), sel)[:, 0].mean() for e in EPS}
    e = max(r, key=r.get)
    return Filt(correction_filter(sigma, e)), e, r[e], r


def gate():
    m = C.load_model("rrdb")
    res, ok = {}, True
    for s, rec in (("BSD100", 27.8477), ("Urban100", 27.0342)):
        v = scores(m, IDENT, load_set(s))[:, 0].mean()
        res[s] = float(v)
        ok &= abs(v - rec) <= 0.01
        log(f"gate clean {s}: {v:.4f} (recorded {rec})")
    sel, s14 = load_set("select"), load_set("Set14")
    for sg in (3.5 / 2 ** 0.5, 4.5 / 2 ** 0.5):
        f, e, v, _ = best_cf(m, sg, degraded(sel, "select", sg, 0, rounded=False))
        d = degraded(s14, "Set14", sg, 0, rounded=False)
        a, b = scores(m, IDENT, d)[:, 0].mean(), scores(m, f, d)[:, 0].mean()
        res[f"Set14_{sg:.3f}"] = [float(a), float(b), e]
        ok &= (b - a) >= 3.0
        log(f"gate correction filter, Set14, sigma {sg:.3f}: {a:.3f} -> {b:.3f} (gain {b - a:+.3f}, eps {e})")
    json.dump(dict(res=res, ok=bool(ok)), open(os.path.join(OUT, "gate.json"), "w"), indent=1)
    log("GATE", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 3)


def run():
    m0, m = C.load_model("rrdb"), C.load_model("rrdb")
    sd0 = {k: v.clone() for k, v in m0.state_dict().items()}
    fit, sel = load_set("fit"), load_set("select")
    tests = {s: load_set(s) for s in ("dev", "BSD100", "Urban100")}
    rows, choices = [], {}

    def record(cell, method, net, pre, data):
        for s, d in data.items():
            for (iid, _, _), (p, q) in zip(d, scores(net, pre, d, ssim=True)):
                rows.append([cell, s, method, iid, p, q])

    record("bicubic", "base", m0, IDENT, tests)
    for cell, (sigma, noise) in CELLS.items():
        t0 = time.time()
        dfit, dsel = degraded(fit, "fit", sigma, noise), degraded(sel, "select", sigma, noise)
        ch = {"none": dict(select=float(scores(m0, IDENT, dsel)[:, 0].mean()))}
        pres, nets = {"none": IDENT}, {"none": sd0}
        pres["CF"], e, v, allr = best_cf(m0, sigma, dsel)
        ch["CF"] = dict(select=float(v), eps=e, all={str(k): float(x) for k, x in allr.items()})
        Gs, Bs = lsf_gram(dfit, fit)
        r = {lam: float(scores(m0, lsf(Gs, Bs, lam), dsel)[:, 0].mean()) for lam in LSF_LAM}
        lam = max(r, key=r.get)
        pres["LSF"] = lsf(Gs, Bs, lam)
        ch["LSF"] = dict(select=r[lam], lam=lam, all={str(k): x for k, x in r.items()})
        nets["CF"] = nets["LSF"] = sd0
        fbest = "CF" if ch["CF"]["select"] >= ch["LSF"]["select"] else "LSF"
        log(cell, "filters", {k: round(x["select"], 3) for k, x in ch.items()})

        def edit(tag, pre):
            xd, xc, ys = fit_inputs(pre, dfit, fit)
            # W1
            m.load_state_dict(sd0)
            v, l1 = w1(m, xd, ys, pre, dsel)
            nets[tag + "W1"], pres[tag + "W1"] = {k: x.clone() for k, x in m.state_dict().items()}, pre
            ch[tag + "W1"] = dict(select=float(v), lam=l1)
            log(cell, tag + "W1", round(float(v), 3))
            if not tag:                                    # W2 only without a filter, as planned
                best = (-1e9, None)
                for l2 in C.LAMS:
                    m.load_state_dict(sd0)
                    match_first(m, m0, xd, xc, l2)
                    v = float(scores(m, pre, dsel)[:, 0].mean())
                    if v > best[0]:
                        best = (v, l2)
                        nets["W2"] = {k: x.clone() for k, x in m.state_dict().items()}
                pres["W2"] = pre
                ch["W2"] = dict(select=best[0], lam=best[1])
                log(cell, "W2", round(best[0], 3))
            best = -1e9
            for l3 in W3_LAM:
                m.load_state_dict(sd0)
                match_all(m, m0, xd, xc, l3)
                vm = float(scores(m, pre, dsel)[:, 0].mean())
                v, l1 = w1(m, xd, ys, pre, dsel)
                log(cell, tag + "W3", "lambda", l3, "before the last layer", round(vm, 3), "after", round(float(v), 3))
                if v > best:
                    best = float(v)
                    nets[tag + "W3"] = {k: x.clone() for k, x in m.state_dict().items()}
                    ch[tag + "W3"] = dict(select=best, lam=l3, lam_last=l1, before_last=vm)
            pres[tag + "W3"] = pre
            torch.cuda.empty_cache()

        edit("", IDENT)
        edit("F+", pres[fbest])
        B = max(("none", "CF", "LSF"), key=lambda k: ch[k]["select"])
        E = max((k for k in ch if k not in ("none", "CF", "LSF")), key=lambda k: ch[k]["select"])
        choices[cell] = dict(sigma=sigma, noise=noise, filter_in_F=fbest, baseline=B, edit=E, methods=ch)
        json.dump(choices, open(os.path.join(OUT, "choices.json"), "w"), indent=1)   # fixed before the test sets are scored
        log(cell, "chosen on select: baseline", B, "edit", E)
        data = {s: degraded(d, s, sigma, noise) for s, d in tests.items()}
        for k in ch:
            m.load_state_dict(nets[k])
            record(cell, k, m, pres[k], data)
        torch.save({k: {n: x.cpu() for n, x in nets[k].items() if not torch.equal(x, sd0[n])} for k in nets if nets[k] is not sd0},
                   os.path.join(OUT, f"edits_{cell}.pt"))
        torch.save({k: (pres[k].k.cpu(), pres[k].b.cpu()) for k in ("CF", "LSF")}, os.path.join(OUT, f"filters_{cell}.pt"))
        with open(os.path.join(OUT, "final.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["cell", "set", "method", "image", "psnr_y", "ssim_y"])
            w.writerows(rows)
        log(cell, f"done in {(time.time() - t0) / 60:.1f} min")
    log("ALL DONE")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"check": check, "gate": gate, "run": run}[sys.argv[1]]()
