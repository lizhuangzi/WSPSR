"""SR degradation shift, stage 0: script only (protocol_log.md, plan frozen 2026-12-07, third draft). RRDB PSNR x4.

  python sr_shift_s0.py check    self-tests on fit / select images only
  python sr_shift_s0.py run      estimator trained on fit, chosen on select; then the 13 conditions on BSD100 and Urban100, once

Script S: per image, features of the LR image alone -> nearest neighbours among fit images degraded over the family ->
set estimate -> "no edit" or W3 on fit pairs synthesised with the estimate. No HR of a scored image is used by any method
except for scoring; "W3 true" and FT-long know the degradation and are ceilings.
"""
import csv, json, os, sys, time, zlib
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import sr_common as C
import sr_blur_small as S
import sr_blur_ft as FT
import sr_blur_unpaired as U

OUT = os.environ.get("SRSH_OUT", "/hy-tmp/proj/results/sr_shift")
RNET = os.path.join(os.environ.get("IQA_STORE", "/hy-tmp/iqa_edit"), "sr_art", "w", "RealESRNet_x4plus.pth")
R = 16                                                   # kernels live on 2R x 2R HR offsets -R + 0.5 ... R - 0.5
DRAWS, NBS, KS, NVAL = 80, [8, 12], [1, 5, 15], 24
SETS = ("BSD100", "Urban100")
log = S.log
G = lambda s1, s2=None, th=0.0, **kw: dict(type="gauss", s1=s1, s2=s1 if s2 is None else s2, th=th, **kw)
CONDS = {
    "clean": dict(type="clean"),
    "narrow_N0": G(0.6), "narrow_N5": G(0.6, noise=5), "wide_N0": G(2.8), "wide_N5": G(2.8, noise=5),
    "F1_aniso": G(0.8, 3.0, np.deg2rad(30)), "F2_disk": dict(type="disk", r=2.5),
    "F3_line": dict(type="line", L=9.0, th=np.deg2rad(45)), "F4_wide_jpeg": G(2.8, jpeg=60),
    "O1_chroma": dict(type="chroma", sig=[0.6, 1.8, 3.0]), "O2_sharp": dict(type="sharp", radius=2.0, amount=1.5),
    "O3_corr": dict(type="corr", s1=1.5, sd=8.0, nb=1.0), "O4_double": dict(type="double"),
}
FAMILY = [c for c in CONDS if c[0] in "nwF"]
OUTSIDE = [c for c in CONDS if c[0] == "O"]


# ---------------------------------------------------------------- degradations

def kernel(spec):
    """2R x 2R numpy kernel, sum 1, on HR offsets from the sampling position 4i + 1.5 (rows = y, columns = x)."""
    o = np.arange(2 * R) - R + 0.5
    y, x = np.meshgrid(o, o, indexing="ij")
    t = spec["type"]
    if t == "bicubic":
        k1 = C._cubic(o / 4.0)
        k = np.outer(k1, k1)
    elif t == "gauss":
        c, s = np.cos(spec["th"]), np.sin(spec["th"])
        a, b = x * c + y * s, -x * s + y * c
        k = np.exp(-a ** 2 / (2 * spec["s1"] ** 2) - b ** 2 / (2 * spec["s2"] ** 2))
    elif t == "disk":
        k = np.clip(spec["r"] + 0.5 - np.hypot(x, y), 0, 1)
    elif t == "line":
        c, s = np.cos(spec["th"]), np.sin(spec["th"])
        k = sum(np.exp(-((x - u * c) ** 2 + (y - u * s) ** 2) / (2 * 0.5 ** 2)) for u in np.linspace(-spec["L"] / 2, spec["L"] / 2, int(4 * spec["L"]) + 1))
    else:
        raise KeyError(t)
    return k / k.sum()


def kt(spec):
    return torch.from_numpy(kernel(spec)).to(C.DEV)


def blur_down(x, k):
    """x (3, H, W) double; k (2R, 2R) or (3, 2R, 2R). Filter and sample at HR positions 4i + 1.5, symmetric border."""
    k = k if k.dim() == 3 else k[None].repeat(3, 1, 1)
    return F.conv2d(S.pad_sym(x[None], R - 2), k[:, None], stride=4, groups=3)[0]


def lr_gauss(a, sigma):
    r = int(np.ceil(3 * sigma))
    g = torch.exp(-torch.arange(-r, r + 1, device=a.device, dtype=a.dtype) ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    a = F.conv2d(S.pad_sym(a[None], r), g.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    return F.conv2d(a, g.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)[0]


def degrade(hr, spec, name):
    """uint8 HWC HR -> uint8 HWC LR. Order: blur and sampling, noise, rounding, JPEG."""
    t = spec["type"]
    rs = np.random.RandomState(zlib.crc32(name.encode()) & 0x7FFFFFFF)
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(C.DEV).permute(2, 0, 1).double()
    if t == "chroma":
        a = blur_down(x, torch.stack([kt(G(s)) for s in spec["sig"]]))
    elif t == "sharp":
        a = torch.from_numpy(C.matlab_down(hr)).to(C.DEV).permute(2, 0, 1).double()
        a = a + spec["amount"] * (a - lr_gauss(a, spec["radius"]))
    elif t == "double":
        h, w = hr.shape[0] // 4, hr.shape[1] // 4
        d = torch.from_numpy(C.matlab_down(np.ascontiguousarray(hr[:h // 2 * 8, :w // 2 * 8]), 8)).to(C.DEV).permute(2, 0, 1).double()
        a = F.interpolate(d[None], scale_factor=2, mode="bilinear", align_corners=False)
        a = F.pad(a, (0, w - a.shape[3], 0, h - a.shape[2]), mode="replicate")[0]
    elif t == "corr":
        a = blur_down(x, kt(G(spec["s1"])))
        a = a + lr_gauss(torch.from_numpy(rs.randn(*a.shape)).to(C.DEV) * spec["sd"], spec["nb"])
    else:
        a = blur_down(x, kt(spec))
    if spec.get("noise"):
        a = a + torch.from_numpy(rs.randn(*a.shape)).to(C.DEV) * spec["noise"]
    lr = a.round().clamp(0, 255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    if spec.get("jpeg"):
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(lr[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, int(spec["jpeg"])])
        lr = np.ascontiguousarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1])
    return lr


def degraded(data, s, spec):
    """[(id, HR, LR under spec)]; the clean condition keeps the set's own bicubic LR."""
    return data if spec["type"] == "clean" else [(iid, hr, degrade(hr, spec, f"{s}/{iid}")) for iid, hr, _ in data]


def nearest_cell(spec):
    """The cell of 2026-12-04 whose ridge values are reused: by the width of the kernel and by noise or JPEG."""
    t = spec["type"]
    if t in ("sharp", "double", "clean"):
        w = 0.0
    else:
        k = np.mean([kernel(G(s)) for s in spec["sig"]], 0) if t == "chroma" else kernel(G(spec["s1"]) if t == "corr" else spec)
        o = np.arange(2 * R) - R + 0.5
        w = float(np.sqrt(((k.sum(1) * o ** 2).sum() + (k.sum(0) * o ** 2).sum()) / 2))
    noisy = spec.get("noise", 0) >= 2.5 or bool(spec.get("jpeg")) or t == "corr"
    return ("wide" if w >= 1.7 else "narrow") + ("_N5" if noisy else "_N0")


# ---------------------------------------------------------------- script S: features and estimator

_HANN = None


def raw_features(lr):
    """LR uint8 HWC -> (64 x 64 Welch log power spectrum of the luminance, three scalars: JPEG h, JPEG v, noise)."""
    global _HANN
    x = torch.from_numpy(np.ascontiguousarray(lr)).to(C.DEV).permute(2, 0, 1).double()
    y = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
    if _HANN is None:
        h = torch.hann_window(64, periodic=True, dtype=torch.float64, device=C.DEV)
        _HANN = torch.outer(h, h)
    t = y.unfold(0, 64, 32).unfold(1, 64, 32).reshape(-1, 64, 64)
    t = (t - t.mean((1, 2), keepdim=True)) * _HANN
    P = torch.log(torch.fft.fft2(t).abs().pow(2).mean(0) + 1e-3)
    sc = []
    for d in (y[:, 1:] - y[:, :-1], (y[1:] - y[:-1]).T):                 # differences across columns, across rows
        m = d.abs().mean(0)
        edge = (torch.arange(len(m), device=C.DEV) % 8) == 7
        sc.append(torch.log((m[edge].mean() + 0.1) / (m[~edge].mean() + 0.1)))
    h2, w2 = y.shape[0] // 2 * 2, y.shape[1] // 2 * 2
    q = y[:h2, :w2]
    hh = (q[0::2, 0::2] - q[0::2, 1::2] - q[1::2, 0::2] + q[1::2, 1::2]) / 2
    sc.append(torch.log(hh.abs().median() / 0.6745 + 0.1))
    return P.float(), torch.stack(sc).float()


_BINS = {}


def binned(P, sc, nb):
    """(N, 64, 64), (N, 3) -> (N, 4 nb + 4): radial bins by four orientations, level of the lowest bin removed."""
    if nb not in _BINS:
        f = torch.fft.fftfreq(64, device=C.DEV)
        fy, fx = torch.meshgrid(f, f, indexing="ij")
        r = torch.hypot(fx, fy)
        ang = (torch.atan2(fy, fx) % np.pi + np.pi / 8) % np.pi
        sec = (ang / (np.pi / 4)).long().clamp(0, 3)
        rb = ((r - 0.02) / (0.48 / nb)).floor().long()
        M = torch.zeros(4 * nb + 1, 64 * 64, device=C.DEV)
        for b in range(nb):
            for s in range(4):
                sel = ((rb == b) & (sec == s) & (r >= 0.02)).reshape(-1).float()
                M[4 * b + s] = sel / sel.sum().clamp_min(1)
        sel = (r > 0.5).reshape(-1).float()
        M[4 * nb] = sel / sel.sum()
        _BINS[nb] = M
    f = P.reshape(len(P), -1) @ _BINS[nb].T
    f = f - f[:, :4].mean(1, keepdim=True)
    return torch.cat([f, sc], 1)


def draw(rs):
    u = rs.rand()
    if u < 0.15:
        spec = dict(type="bicubic")
    elif u < 0.60:
        s1 = rs.uniform(0.4, 3.2)
        spec = G(s1) if rs.rand() < 0.4 else G(s1, rs.uniform(0.4, 3.2), rs.uniform(0, np.pi))
    elif u < 0.80:
        spec = dict(type="disk", r=rs.uniform(1.0, 4.0))
    else:
        spec = dict(type="line", L=rs.uniform(3.0, 13.0), th=rs.uniform(0, np.pi))
    spec["noise"] = 0.0 if rs.rand() < 0.4 else float(rs.uniform(0, 8))
    spec["jpeg"] = 0 if rs.rand() < 0.55 else int(rs.choice([80, 60, 40]))
    return spec


class Estimator:
    def __init__(self, fit, draws, seed=0):
        rs = np.random.RandomState(seed)
        self.specs, P, sc = [], [], []
        for iid, hr, _ in fit:
            for j in range(draws):
                spec = draw(rs)
                p, s = raw_features(degrade(hr, spec, f"est/{iid}/{j}"))
                self.specs.append(spec); P.append(p); sc.append(s)
        self.P, self.sc = torch.stack(P), torch.stack(sc)
        self.K = torch.stack([kt(s).float().reshape(-1) for s in self.specs])
        self.noise = torch.tensor([s["noise"] for s in self.specs], device=C.DEV)
        self.jpeg = torch.tensor([s["jpeg"] for s in self.specs], device=C.DEV)
        self.X = {}

    def table(self, nb):
        if nb not in self.X:
            f = binned(self.P, self.sc, nb)
            mu, sd = f.mean(0), f.std(0).clamp_min(1e-6)
            self.X[nb] = ((f - mu) / sd, mu, sd)
        return self.X[nb]

    @staticmethod
    def medoid(K):
        return int(torch.cdist(K, K).sum(1).argmin())

    def estimate(self, lrs, nb, k):
        """Set estimate from LR images: medoid kernel of the per-image estimates, median noise, most frequent JPEG."""
        X, mu, sd = self.table(nb)
        pick, noise, jpeg = [], [], []
        for lr in lrs:
            p, s = raw_features(lr)
            f = (binned(p[None], s[None], nb) - mu) / sd
            idx = torch.cdist(f, X)[0].topk(k, largest=False).indices
            pick.append(int(idx[self.medoid(self.K[idx])]))
            noise.append(float(self.noise[idx].median()))
            jpeg.append(int(self.jpeg[idx].mode().values))
        i = pick[self.medoid(self.K[pick])]
        spec = {a: b for a, b in self.specs[i].items() if a not in ("noise", "jpeg")}
        spec["noise"] = float(np.median(noise))
        spec["jpeg"] = int(np.bincount(np.array(jpeg)).argmax())
        types = {t: sum(self.specs[j]["type"] == t for j in pick) for t in ("bicubic", "gauss", "disk", "line")}
        return spec, types


def no_edit(spec):
    return spec["type"] == "bicubic" and spec["noise"] < 1 and not spec["jpeg"]


def spec_error(est, true):
    kt_, ke = kernel(true), kernel(est)
    return float(np.linalg.norm(ke - kt_) / np.linalg.norm(kt_) + abs(est["noise"] - true.get("noise", 0)) / 8 + (est["jpeg"] != true.get("jpeg", 0)))


# ---------------------------------------------------------------- methods

class Pairs:
    """Random aligned patches of the synthesised fit pairs (the same LR images W3 is fitted on), for FT-equal."""

    def __init__(self, dfit):
        self.lr = [torch.from_numpy(lr).to(C.DEV).permute(2, 0, 1).float() for _, _, lr in dfit]
        self.hr = [torch.from_numpy(hr).to(C.DEV).permute(2, 0, 1) for _, hr, _ in dfit]

    def batch(self, rng, gen):
        xs, ys, P = [], [], FT.P
        for _ in range(FT.BATCH):
            i = rng.randint(len(self.lr))
            lr, hr = self.lr[i], self.hr[i]
            y, x = rng.randint(lr.shape[1] - P + 1), rng.randint(lr.shape[2] - P + 1)
            k, f = rng.randint(4), rng.randint(2)
            a, b = lr[:, y:y + P, x:x + P], hr[:, 4 * y:4 * (y + P), 4 * x:4 * (x + P)]
            if f:
                a, b = a.flip(-1), b.flip(-1)
            xs.append(torch.rot90(a, k, (-2, -1)))
            ys.append(torch.rot90(b, k, (-2, -1)))
        return torch.stack(xs) / 255, torch.stack(ys).float() / 255


def fits(m, m0, sd0, fit, spec, ch, per_step, want_ft=True):
    """Synthesised fit pairs under spec -> (W3 state dict, LSF filter, FT-equal state dict or None, info)."""
    cell = nearest_cell(spec)
    dfit = [(iid, hr, degrade(hr, spec, f"fit/{iid}")) for iid, hr, _ in fit]
    w3, sec = FT.w3_timed(m, m0, sd0, fit, dfit, ch[cell]["methods"]["W3"])
    Gs, Bs = S.lsf_gram(dfit, fit)
    f = S.lsf(Gs, Bs, ch[cell]["methods"]["LSF"]["lam"])
    ft, info = None, dict(cell=cell, w3_seconds=sec)
    if want_ft:
        n = max(1, int(sec / per_step))
        ft, i = FT.train(m, sd0, None, Pairs(dfit), n, 3e-4)
        info.update(ft_steps=n, ft_seconds=i["seconds"], ft_loss=[i["loss_first"], i["loss_last"]])
    return w3, f, ft, info


def step_time(m, sd0, fit):
    data = Pairs([(i, hr, lr) for i, hr, lr in fit[:8]])
    FT.train(m, sd0, None, data, 5, 0.0)
    return FT.train(m, sd0, None, data, 30, 0.0)[1]["seconds"] / 30


def realesrnet():
    import spandrel
    m = spandrel.ModelLoader().load_from_file(RNET).model.to(C.DEV).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


# ---------------------------------------------------------------- stages

def check():
    fit, sel = S.load_set("fit"), S.load_set("select")
    # 1. sampling position: a ramp through every kernel type comes out at 4i + 1.5
    ramp = torch.arange(160, dtype=torch.float64, device=C.DEV).view(1, 1, -1).repeat(3, 160, 1)
    for spec in (dict(type="bicubic"), G(0.6), G(2.8), CONDS["F1_aniso"], CONDS["F2_disk"], CONDS["F3_line"]):
        d = (blur_down(ramp, kt(spec))[0, 20, 5:-5] - (4 * torch.arange(40, device=C.DEV)[5:-5] + 1.5)).abs().max().item()
        log("ramp", spec["type"], f"{d:.2e}")
        assert d < 1e-6
    # 2. the isotropic Gaussian equals the degradation of 2026-12-04, the bicubic kernel equals the packaged LR
    hr = np.ascontiguousarray(sel[0][1][:400, :600])
    for sg in (0.6, 2.8):
        d = np.abs(degrade(hr, G(sg), "x").astype(int) - FT._slow(hr, sg, 0, "x").astype(int))
        log(f"gauss {sg} against sr_blur_small.degrade: max {d.max()}, differing {int((d > 0).sum())} of {d.size}")
        assert d.max() <= 1 and (d > 0).mean() < 1e-3
    d = np.abs(degrade(sel[0][1], dict(type="bicubic"), "x").astype(int) - sel[0][2].astype(int))
    log(f"bicubic kernel against the packaged LR: mean {d.mean():.4f}, max {d.max()}")
    assert d.mean() < 0.2
    for c in OUTSIDE + ["F4_wide_jpeg", "narrow_N5"]:
        a = degrade(hr, CONDS[c], "x")
        assert a.shape == (100, 150, 3) and (a == degrade(hr, CONDS[c], "x")).all()
        log(c, "LR mean", round(float(a.mean()), 2), "HR mean", round(float(hr.mean()), 2), "nearest cell", nearest_cell(CONDS[c]))
    # 3. estimator on a small table: fit images 0-5 for the table, select images for the probe
    t0 = time.time()
    est = Estimator(fit[:6], 40)
    log(f"table of {len(est.specs)} samples in {time.time() - t0:.1f} s")
    for c in ("clean", "wide_N0", "narrow_N5", "F2_disk", "F4_wide_jpeg"):
        spec, types = est.estimate([lr for _, _, lr in degraded(sel[:8], "select", CONDS[c])], 8, 5)
        log("probe", c, json.dumps(spec), types, "no edit" if no_edit(spec) else "edit")
    # 4. the methods run: W3, LSF and FT-equal from a spec, U0, Real-ESRNet
    ch, m0, m, sd0 = FT.setup()
    per = step_time(m, sd0, fit)
    w3, f, ft, info = fits(m, m0, sd0, fit[:4], CONDS["F2_disk"], ch, per)
    probe = degraded(sel[:4], "select", CONDS["F2_disk"])
    r = {"none": S.scores(m0, S.IDENT, probe)[:, 0].mean(), "LSF": S.scores(m0, f, probe)[:, 0].mean()}
    for k, sd in (("W3", w3), ("FT", ft)):
        m.load_state_dict(sd)
        r[k] = S.scores(m, S.IDENT, probe)[:, 0].mean()
    rst = U.patch_stats([lr for _, _, lr in fit[:10]], 7)
    r["U0"] = S.scores(m0, U.u0(U.patch_stats([lr for _, _, lr in probe], 7), rst, 7, 1e-4, True), probe)[:, 0].mean()
    rn = realesrnet()
    r["RealESRNet"] = S.scores(rn, S.IDENT, probe)[:, 0].mean()
    r["RealESRNet_clean"], r["none_clean"] = S.scores(rn, S.IDENT, sel[:4])[:, 0].mean(), S.scores(m0, S.IDENT, sel[:4])[:, 0].mean()
    log("disk, 4 select images, fits on 4 fit images:", {k: round(float(v), 3) for k, v in r.items()}, json.dumps(info), f"step {per:.3f} s")
    assert r["W3"] > r["none"] and np.isfinite(list(map(float, r.values()))).all()
    log("CHECK PASS")


def run():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "s0.csv")
    assert not os.path.exists(path)
    fit, sel = S.load_set("fit"), S.load_set("select")
    ch, m0, m, sd0 = FT.setup()
    rn = realesrnet()
    info = dict(conds={c: {a: (float(b) if isinstance(b, (float, np.floating)) else b) for a, b in s.items()} for c, s in CONDS.items()})
    # --- estimator: table from fit, choice on select
    t0 = time.time()
    est = Estimator(fit, DRAWS)
    log(f"table of {len(est.specs)} samples in {(time.time() - t0) / 60:.1f} min")
    rs = np.random.RandomState(1)
    val = [draw(rs) for _ in range(NVAL)]
    vlr = [[lr for _, _, lr in degraded(sel, f"val{j}", s)] for j, s in enumerate(val)]
    err = {}
    for nb in NBS:
        for k in KS:
            err[f"{nb}|{k}"] = float(np.mean([spec_error(est.estimate(l, nb, k)[0], s) for l, s in zip(vlr, val)]))
    best = min(err, key=err.get)
    nb, k = map(int, best.split("|"))
    sc, tc = est.estimate([lr for _, _, lr in sel], nb, k)
    info["estimator"] = dict(error=err, chosen=dict(nb=nb, k=k), select_clean=dict(spec=sc, types=tc, no_edit=no_edit(sc)))
    log("estimator", json.dumps(info["estimator"]))
    per = step_time(m, sd0, fit)
    info["ft_step_seconds"] = per
    json.dump(info, open(os.path.join(OUT, "s0.json"), "w"), indent=1)       # fixed before a scored image is read
    # --- scored sets
    tests = {s: S.load_set(s) for s in SETS}
    rst = U.patch_stats([lr for _, _, lr in fit], 7)
    rows, info["runs"] = [], {}

    def record(cond, s, method, net, pre, data, sd=None):
        if sd is not None:
            net.load_state_dict(sd)
        for (iid, _, _), p in zip(data, S.scores(net, pre, data)[:, 0]):
            rows.append([cond, s, method, iid, p])

    for cond, spec in CONDS.items():
        t0, R_ = time.time(), {}
        true = None
        if cond != "clean":
            w3t, _, _, it = fits(m, m0, sd0, fit, spec, ch, per, want_ft=False)
            true = w3t
            R_["true"] = it
        for s in SETS:
            data = degraded(tests[s], s, spec)
            lrs = [lr for _, _, lr in data]
            e, types = est.estimate(lrs, nb, k)
            R_[s] = dict(estimate=e, types=types, no_edit=no_edit(e))
            if cond != "clean":
                R_[s]["error"] = spec_error(e, spec) if spec["type"] in ("bicubic", "gauss", "disk", "line") else None
            record(cond, s, "none", m0, S.IDENT, data)
            record(cond, s, "RealESRNet", rn, S.IDENT, data)
            record(cond, s, "U0", m0, U.u0(U.patch_stats(lrs, 7), rst, 7, 1e-4, True), data)
            if no_edit(e):
                for k_ in ("LSF_est", "W3_est", "FT_equal"):
                    record(cond, s, k_, m0, S.IDENT, data)
            else:
                w3, f, ft, i = fits(m, m0, sd0, fit, e, ch, per)
                R_[s].update(i)
                record(cond, s, "LSF_est", m0, f, data)
                record(cond, s, "W3_est", m, S.IDENT, data, w3)
                record(cond, s, "FT_equal", m, S.IDENT, data, ft)
            if true is not None:
                record(cond, s, "W3_true", m, S.IDENT, data, true)
            if cond in S.CELLS:
                record(cond, s, "FT_long", m, S.IDENT, data, torch.load(os.path.join(FT.OUT, f"long_{cond}.pt"), map_location=C.DEV))
            log(cond, s, json.dumps(R_[s]))
            torch.cuda.empty_cache()
        info["runs"][cond] = R_
        json.dump(info, open(os.path.join(OUT, "s0.json"), "w"), indent=1)
        with open(path + ".part", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["cond", "set", "method", "image", "psnr_y"])
            w.writerows(rows)
        log(cond, f"done in {(time.time() - t0) / 60:.1f} min")
    os.replace(path + ".part", path)
    log("RUN DONE")


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1]]()
