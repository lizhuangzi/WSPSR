"""SR blur kernels: blind weight edit from unpaired second-order statistics (protocol_log.md, plan frozen 2026-12-05). RRDB x4.

  python sr_blur_unpaired.py check    self-test (synthetic Gaussians, identity case, folding), timing
  python sr_blur_unpaired.py run      hyperparameters on select (one setting for all conditions), then dev
"""
import csv, itertools, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
import sr_common as C
import sr_blur_small as S
import sr_blur_ft as FT                      # GPU degradation (checked against the original in sr_blur_ft check), setup()

OUT = os.environ.get("SRBU_OUT", "/hy-tmp/proj/results/sr_blur_unpaired")
PS, RIDGES, GAMMAS, CROP = [7, 11, 15], [1e-4, 1e-3, 1e-2], [0.5, 1.0], 256
CONDS = {"clean": None, **S.CELLS}
log = S.log


class Acc:
    """Mean and covariance of rows."""

    def __init__(self, n):
        self.n, self.s, self.G = 0, torch.zeros(n, dtype=torch.float64, device=C.DEV), torch.zeros(n, n, dtype=torch.float64, device=C.DEV)

    def add(self, Z):
        self.n += len(Z)
        self.s += Z.sum(0).double()
        self.G += (Z.T @ Z).double()

    def add_conv(self, z):                              # input z (1, C, H, W) of a 3x3 convolution with zero padding 1
        zp, H = F.pad(z, (1, 1, 1, 1)), z.shape[2]
        step = max(1, 20_000_000 // (z.shape[1] * 9 * z.shape[3]))
        for r0 in range(0, H, step):
            self.add(F.unfold(zp[:, :, r0:min(H, r0 + step) + 2], 3)[0].T)

    def stats(self):
        mu = self.s / self.n
        return mu, self.G / self.n - torch.outer(mu, mu)


def ot(Sd, Sc, ridge):
    """Optimal-transport map between N(0, Sd) and N(0, Sc): A Sd A^T = Sc, A symmetric positive semi-definite."""
    n = len(Sd)
    Sd = Sd + ridge * Sd.diagonal().mean() * torch.eye(n, dtype=torch.float64, device=Sd.device)
    e, v = torch.linalg.eigh(Sd)
    e = e.clamp_min(1e-12 * e.max())
    R, Ri = (v * e.sqrt()) @ v.T, (v / e.sqrt()) @ v.T
    M = R @ Sc @ R
    e2, v2 = torch.linalg.eigh((M + M.T) / 2)
    return Ri @ ((v2 * e2.clamp_min(0).sqrt()) @ v2.T) @ Ri


# ---------------------------------------------------------------- U0: blind spectrum-matching input filter

def patch_stats(lrs, p):
    accs = [Acc(p * p) for _ in range(3)]
    for lr in lrs:
        x = C.t(lr)[None]
        for c in range(3):
            accs[c].add(F.unfold(x[:, c:c + 1], p)[0].T)
    return [a.stats() for a in accs]


def u0(tst, rst, p, ridge, norm):
    ks, bs, ctr = [], [], (p * p) // 2
    for (mud, Sd), (muc, Sc) in zip(tst, rst):
        f = ot(Sd, Sc, ridge)[ctr]
        if norm:
            f, b = f / f.sum(), torch.zeros((), dtype=torch.float64, device=f.device)
        else:
            b = muc[ctr] - f @ mud
        ks.append(f.reshape(1, p, p))
        bs.append(b)
    k, b, r = torch.stack(ks).float(), torch.stack(bs).float(), p // 2
    return lambda x: F.conv2d(F.pad(x, (r, r, r, r), mode="reflect"), k, b, groups=3)


# ---------------------------------------------------------------- U3: the same step at the inputs of deeper convolutions

def crop(x):
    h, w = min(CROP, x.shape[2]), min(CROP, x.shape[3])
    y, a = (x.shape[2] - h) // 2, (x.shape[3] - w) // 2
    return x[:, :, y:y + h, a:a + w]


def sites(m, xs, visit):
    """Runs the crops xs through m in forward order; visit(index, conv, accumulated statistics) may edit the convolution."""
    sub = m.model[1].sub
    cd = [m.model[0](x) for x in xs]
    for i in range(23):
        conv, box = sub[i].RDB3.conv5[0], {}
        h = conv.register_forward_hook(lambda mod, inp, out: box.update(z=inp[0]))
        acc = Acc(conv.in_channels * 9)
        for j in range(len(cd)):
            sub[i](cd[j])
            acc.add_conv(box["z"])
        h.remove()
        visit(i, conv, acc.stats())
        for j in range(len(cd)):
            cd[j] = sub[i](cd[j])
    acc = Acc(64 * 9)
    for z in cd:
        acc.add_conv(z)
    visit(23, sub[23], acc.stats())


def reference(m0, fit):
    ref = {}
    sites(m0, [crop(C.t(lr)[None]) for _, _, lr in fit], lambda i, conv, st: ref.update({i: st}))
    return ref


def fold(conv, st, rst, ridge, gamma):
    (mud, Sd), (muc, Sc) = st, rst
    n = len(mud)
    A = (1 - gamma) * torch.eye(n, dtype=torch.float64, device=mud.device) + gamma * ot(Sd, Sc, ridge)
    W = conv.weight.data.reshape(conv.out_channels, -1).double()
    conv.bias.data += (W @ ((1 - gamma) * mud + gamma * muc - A @ mud)).float()
    conv.weight.data = (W @ A).float().reshape(conv.weight.shape)


def u3(m, sd0, pre, lrs, ref, ridge, gamma):
    m.load_state_dict(sd0)
    sites(m, [crop(pre(C.t(lr)[None])) for lr in lrs], lambda i, conv, st: fold(conv, st, ref[i], ridge, gamma))


# ---------------------------------------------------------------- stages

def data(setname, cond):
    d = S.load_set(setname)
    return d if CONDS[cond] is None else S.degraded(d, setname, *CONDS[cond])


def check():
    ch, m0, m, sd0 = FT.setup()
    g = torch.Generator(device=C.DEV).manual_seed(0)
    X, Y = [torch.randn(40, 40, generator=g, device=C.DEV, dtype=torch.float64) for _ in range(2)]
    Sd, Sc = X @ X.T, Y @ Y.T
    A = ot(Sd, Sc, 0.0)
    e = float((A @ Sd @ A.T - Sc).norm() / Sc.norm())
    log(f"synthetic Gaussians: relative error of A Sd A^T = Sc {e:.1e}, asymmetry {float((A - A.T).norm() / A.norm()):.1e}")
    assert e < 1e-8
    fit = S.load_set("fit")[:6]
    lrs = [lr for _, _, lr in fit]
    base = S.scores(m0, S.IDENT, fit)[:, 0].mean()
    for p in PS:
        st = patch_stats(lrs, p)
        for norm in (False, True):
            v = S.scores(m0, u0(st, st, p, 1e-4, norm), fit)[:, 0].mean()
            log(f"identity case U0 p={p} norm={norm}: {base:.4f} -> {v:.4f}")
            assert abs(v - base) < 0.02
    t0 = FT.sync()
    ref = reference(m0, fit)
    t1 = FT.sync()
    u3(m, sd0, S.IDENT, lrs, ref, 1e-4, 1.0)
    t2 = FT.sync()
    v = S.scores(m, S.IDENT, fit)[:, 0].mean()
    log(f"identity case U3: {base:.4f} -> {v:.4f}; reference {t1 - t0:.1f} s, fit {t2 - t1:.1f} s for 6 images")
    assert abs(v - base) < 0.02
    # folding: the edited convolution on z equals the original convolution on the transported patch
    conv = torch.nn.Conv2d(8, 4, 3, padding=1).to(C.DEV)
    z = torch.randn(1, 8, 20, 20, generator=g, device=C.DEV)
    a, b = Acc(72), Acc(72)
    a.add_conv(z)
    b.add_conv(torch.randn(1, 8, 20, 20, generator=g, device=C.DEV) * 2 + 1)
    W0, b0 = conv.weight.data.clone(), conv.bias.data.clone()
    Z = F.unfold(F.pad(z, (1, 1, 1, 1)), 3)[0].T.double()
    (mud, Sd), (muc, Sc) = a.stats(), b.stats()
    want = (muc + (Z - mud) @ ot(Sd, Sc, 1e-3).T) @ W0.reshape(4, -1).double().T + b0.double()
    fold(conv, a.stats(), b.stats(), 1e-3, 1.0)
    d = float((conv(z)[0].reshape(4, -1).T.double() - want).abs().max())
    log(f"folding: largest difference {d:.1e}")
    assert d < 1e-3
    log("CHECK PASS")


def run():
    os.makedirs(OUT, exist_ok=True)
    ch, m0, m, sd0 = FT.setup()
    fit = S.load_set("fit")
    rlr = [lr for _, _, lr in fit]
    rp = {p: patch_stats(rlr, p) for p in PS}
    ref = reference(m0, fit)
    log("reference statistics done")
    info = {"U0_select": {}, "U3_select": {}}
    sel = {c: data("select", c) for c in CONDS}
    tp = {(c, p): patch_stats([lr for _, _, lr in sel[c]], p) for c in CONDS for p in PS}
    info["none_select"] = {c: float(S.scores(m0, S.IDENT, sel[c])[:, 0].mean()) for c in CONDS}
    for p, ridge, norm in itertools.product(PS, RIDGES, (False, True)):
        r = {c: float(S.scores(m0, u0(tp[c, p], rp[p], p, ridge, norm), sel[c])[:, 0].mean()) for c in CONDS}
        info["U0_select"][f"{p}|{ridge}|{int(norm)}"] = r
        log("U0 select", p, ridge, norm, json.dumps({k: round(x, 3) for k, x in r.items()}), "mean", round(np.mean(list(r.values())), 3))
    k0 = max(info["U0_select"], key=lambda k: np.mean(list(info["U0_select"][k].values())))
    p, ridge0, norm = int(k0.split("|")[0]), float(k0.split("|")[1]), bool(int(k0.split("|")[2]))
    info["U0"] = dict(p=p, ridge=ridge0, norm=norm)
    log("U0 chosen", json.dumps(info["U0"]))
    for ridge, gamma in itertools.product(RIDGES, GAMMAS):
        r = {}
        for c in CONDS:
            pre = u0(tp[c, p], rp[p], p, ridge0, norm)
            t0 = FT.sync()
            u3(m, sd0, pre, [lr for _, _, lr in sel[c]], ref, ridge, gamma)
            dt = FT.sync() - t0
            r[c] = float(S.scores(m, pre, sel[c])[:, 0].mean())
        info["U3_select"][f"{ridge}|{gamma}"] = r
        log("U3 select", ridge, gamma, json.dumps({k: round(x, 3) for k, x in r.items()}), "mean", round(np.mean(list(r.values())), 3), f"last fit {dt:.0f} s")
    k3 = max(info["U3_select"], key=lambda k: np.mean(list(info["U3_select"][k].values())))
    info["U3"] = dict(ridge=float(k3.split("|")[0]), gamma=float(k3.split("|")[1]))
    info["better_on_select"] = "U3" if np.mean(list(info["U3_select"][k3].values())) > np.mean(list(info["U0_select"][k0].values())) else "U0"
    log("U3 chosen", json.dumps(info["U3"]), "better on select:", info["better_on_select"])
    json.dump(info, open(os.path.join(OUT, "unpaired.json"), "w"), indent=1)             # fixed before dev is scored
    del sel, tp
    rows = []

    def put(c, method, dd, v):
        rows.extend([c, method, iid, x] for (iid, _, _), x in zip(dd, v))
        log("dev", c, method, round(float(np.mean(v)), 3))

    for c in CONDS:
        dd = data("dev", c)
        lrs = [lr for _, _, lr in dd]
        put(c, "none", dd, S.scores(m0, S.IDENT, dd)[:, 0])
        pre = u0(patch_stats(lrs, p), rp[p], p, ridge0, norm)
        put(c, "U0", dd, S.scores(m0, pre, dd)[:, 0])
        u3(m, sd0, pre, lrs, ref, **info["U3"])
        put(c, "U3", dd, S.scores(m, pre, dd)[:, 0])
        a, b = [], []
        for one in dd:
            pre = u0(patch_stats([one[2]], p), rp[p], p, ridge0, norm)
            a.append(S.scores(m0, pre, [one])[0, 0])
            u3(m, sd0, pre, [one[2]], ref, **info["U3"])
            b.append(S.scores(m, pre, [one])[0, 0])
        put(c, "U0-single", dd, a)
        put(c, "U3-single", dd, b)
        with open(os.path.join(OUT, "unpaired.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["cond", "method", "image", "psnr_y"])
            w.writerows(rows)
    log("UNPAIRED ALL DONE")


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1]]()
