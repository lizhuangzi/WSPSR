"""SR blur kernels: gradient reference for the closed-form edit W3 (protocol_log.md, plan of 2026-12-05). RRDB x4 only.

  python sr_blur_ft.py check    gate (stored W3 scores reproduced) and self-test; fit / select images only for the self-test
  python sr_blur_ft.py short    FT-short (3 learning rates), FT-equal, FT-same, W3+FT (3 learning rates); then one test pass
  python sr_blur_ft.py long     FT-long (10,000 steps, checkpoint on select); then one test pass
"""
import csv, json, os, sys, time, zlib
import numpy as np
import torch
import sr_common as C
import sr_blur_small as S                      # note: switches gradients off globally; training switches them on locally

OUT = os.environ.get("SRBF_OUT", "/hy-tmp/proj/results/sr_blur_ft")
SRC = S.OUT
LR_FT, LR_W3 = [3e-5, 1e-4, 3e-4], [1e-5, 3e-5, 1e-4]
SHORT, LONG, BATCH, P = 1000, 10000, 16, 64
W3_SITES = ["model.0", *[f"model.1.sub.{i}.RDB3.conv5.0" for i in range(23)], "model.1.sub.23", "model.10"]
log = S.log


_slow, _M = S.degrade, {}


def fast_degrade(hr, sigma, noise, name, rounded=True):
    """S.degrade with the two matrix products on the GPU (double precision); compared with the original in `check`."""
    mats = []
    for n in hr.shape[:2]:
        if (n, sigma) not in _M:
            _M[n, sigma] = torch.from_numpy(S.gauss_matrix(n, sigma)).to(C.DEV)
        mats.append(_M[n, sigma])
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(C.DEV).permute(2, 0, 1).double()
    a = (mats[0] @ x @ mats[1].T).permute(1, 2, 0).cpu().numpy()
    if noise:
        a = a + np.random.RandomState(zlib.crc32(name.encode()) & 0x7FFFFFFF).randn(*a.shape) * noise
    return np.clip(np.round(a), 0, 255).astype(np.uint8) if rounded else a


S.degrade = fast_degrade


def sync():
    torch.cuda.synchronize()
    return time.time()


# ---------------------------------------------------------------- training

class Patches:
    """Random aligned patches from the whole fit images; blurred LR is kept unrounded, fresh noise and rounding per patch."""

    def __init__(self, fit, sigma, noise):
        self.noise = noise
        self.lr = [torch.from_numpy(S.degrade(hr, sigma, 0, "", rounded=False)).to(C.DEV).permute(2, 0, 1).float() for _, hr, _ in fit]
        self.hr = [torch.from_numpy(hr).to(C.DEV).permute(2, 0, 1) for _, hr, _ in fit]

    def batch(self, rng, gen):
        xs, ys = [], []
        for _ in range(BATCH):
            i = rng.randint(len(self.lr))
            lr, hr = self.lr[i], self.hr[i]
            y, x = rng.randint(lr.shape[1] - P + 1), rng.randint(lr.shape[2] - P + 1)
            k, f = rng.randint(4), rng.randint(2)
            a, b = lr[:, y:y + P, x:x + P], hr[:, 4 * y:4 * (y + P), 4 * x:4 * (x + P)]
            if f:
                a, b = a.flip(-1), b.flip(-1)
            xs.append(torch.rot90(a, k, (-2, -1)))
            ys.append(torch.rot90(b, k, (-2, -1)))
        X, Y = torch.stack(xs), torch.stack(ys).float() / 255
        if self.noise:
            X = X + torch.randn(X.shape, generator=gen, device=X.device) * self.noise
        return X.round().clamp(0, 255) / 255, Y


def train(m, start, names, data, steps, lr, dsel=None, every=None, tag=""):
    """Returns (state dict, info). names: parameter names to train (None = all). Time excludes scoring on select."""
    m.load_state_dict(start)
    params = [p for n, p in m.named_parameters() if names is None or n in names]
    assert names is None or len(params) == len(names)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    rng, gen = np.random.RandomState(0), torch.Generator(device=C.DEV).manual_seed(0)
    spent, t0, losses, curve, best = 0.0, sync(), [], {}, (-1e9, None, None)
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr * (0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * (step - 1) / steps)))
        X, Y = data.batch(rng, gen)
        with torch.enable_grad():
            loss = (m(X) - Y).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(loss.detach())
        if every and step % every == 0:
            spent += sync() - t0
            v = float(S.scores(m, S.IDENT, dsel)[:, 0].mean())
            curve[step] = v
            log(tag, "step", step, "select", round(v, 3), f"train time {spent / 60:.1f} min")
            if v > best[0]:
                best = (v, step, {k: x.detach().clone() for k, x in m.state_dict().items()})
            t0 = sync()
    spent += sync() - t0
    for p in m.parameters():
        p.requires_grad_(False)
    opt.zero_grad(set_to_none=True)
    L = torch.stack(losses).cpu().numpy()
    assert np.isfinite(L).all()
    info = dict(steps=steps, lr=lr, seconds=spent, loss_first=float(L[:50].mean()), loss_last=float(L[-50:].mean()))
    if every:
        info.update(curve=curve, best_step=best[1], select=best[0])
        return best[2], info
    sd = {k: x.detach().clone() for k, x in m.state_dict().items()}
    if dsel is not None:
        info["select"] = float(S.scores(m, S.IDENT, dsel)[:, 0].mean())
    return sd, info


# ---------------------------------------------------------------- the closed-form side

def w3_stored(cell, sd0):
    sd = {k: v.clone() for k, v in sd0.items()}
    d = torch.load(os.path.join(SRC, f"edits_{cell}.pt"), map_location=C.DEV)["W3"]
    sd.update(d)
    return sd, set(d)


def w3_timed(m, m0, sd0, fit, dfit, ch):
    """One fit of W3 at the chosen ridge values, timed without any scoring. Returns (state dict, seconds)."""
    m.load_state_dict(sd0)
    t0 = sync()
    xd, xc, ys = S.fit_inputs(S.IDENT, dfit, fit)
    S.match_all(m, m0, xd, xc, ch["lam"])
    cap = C.Capture(m, "rrdb")
    G, B = S.new_gram(cap.conv.in_channels, 3)
    for x, y in zip(xd, ys):
        out = m(x)[0]
        S.conv_gram(G, B, cap.inp, y - out)
    cap.close()
    S.add_to(cap.conv, S.solve(G, B, ch["lam_last"]))
    return {k: v.clone() for k, v in m.state_dict().items()}, sync() - t0


# ---------------------------------------------------------------- stages

def setup():
    ch = json.load(open(os.path.join(SRC, "choices.json")))
    m0, m = C.load_model("rrdb"), C.load_model("rrdb")
    return ch, m0, m, {k: v.clone() for k, v in m0.state_dict().items()}


def stored_scores(cell, s, method):
    r = [float(x["psnr_y"]) for x in csv.DictReader(open(os.path.join(SRC, "final.csv"))) if (x["cell"], x["set"], x["method"]) == (cell, s, method)]
    return float(np.mean(r))


def check():
    ch, m0, m, sd0 = setup()
    probe = S.load_set("select")[:3]
    for cell, (sigma, noise) in S.CELLS.items():
        diff = [np.abs(_slow(hr, sigma, noise, "x/" + i).astype(int) - fast_degrade(hr, sigma, noise, "x/" + i).astype(int)) for i, hr, _ in probe]
        log(f"fast degradation {cell}: {sum(int((d > 0).sum()) for d in diff)} of {sum(d.size for d in diff)} values differ, max {max(d.max() for d in diff)}")
        assert max(d.max() for d in diff) <= 1 and sum((d > 0).sum() for d in diff) <= 1e-4 * sum(d.size for d in diff)
    ok, tests = True, {s: S.load_set(s) for s in ("BSD100", "Urban100")}
    want = {f"{n}.{p}" for n in W3_SITES for p in ("weight", "bias")}
    for cell, (sigma, noise) in S.CELLS.items():
        sd, changed = w3_stored(cell, sd0)
        assert changed <= want, changed - want
        m.load_state_dict(sd)
        for s, d in tests.items():
            v, r = S.scores(m, S.IDENT, S.degraded(d, s, sigma, noise))[:, 0].mean(), stored_scores(cell, s, "W3")
            ok &= abs(v - r) <= 0.01
            log(f"gate {cell} {s}: W3 {v:.4f} (stored {r:.4f})")
    log("GATE", "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(3)
    # augmentation keeps LR and HR aligned: degrading a flipped or rotated image equals flipping or rotating the LR
    fit, sel = S.load_set("fit"), S.load_set("select")[:5]
    hr = fit[0][1][:400, :600]
    base = S.degrade(hr, 2.8, 0, "", rounded=False)
    for name, f in (("flip", lambda a: a[:, ::-1]), ("rot90", lambda a: np.rot90(a, 1, (0, 1)))):
        d = np.abs(S.degrade(np.ascontiguousarray(f(hr)), 2.8, 0, "", rounded=False) - f(base)).max()
        log(f"augmentation {name}: largest LR difference {d:.1e} grey levels")
        assert d < 1e-6
    data = Patches(fit, 2.8, 0)
    full = S.degrade(fit[0][1], 2.8, 0, "")
    assert np.abs(data.lr[0].round().clamp(0, 255).permute(1, 2, 0).cpu().numpy() - full).mean() < 1e-3
    dsel = S.degraded(sel, "select", 2.8, 0)
    m.load_state_dict(sd0)
    v0 = S.scores(m, S.IDENT, dsel)[:, 0].mean()
    _, i0 = train(m, sd0, None, data, 3, 0.0, dsel)
    log(f"learning rate 0: select subset {v0:.4f} -> {i0['select']:.4f}")
    assert abs(v0 - i0["select"]) < 1e-3
    torch.cuda.reset_peak_memory_stats()
    _, i1 = train(m, sd0, None, data, 100, 1e-4, dsel)
    log(f"100 steps: loss {i1['loss_first']:.5f} -> {i1['loss_last']:.5f}, select subset {v0:.3f} -> {i1['select']:.3f}, "
        f"{i1['seconds'] / 100:.3f} s per step, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
    assert i1["loss_last"] < i1["loss_first"]
    _, i2 = train(m, sd0, [f"{n}.{p}" for n in W3_SITES for p in ("weight", "bias")], data, 20, 1e-4)
    log(f"only the W3 weights: {i2['seconds'] / 20:.3f} s per step")
    log("CHECK PASS")


def record(rows, m, cell, method, sd, degraded_tests):
    m.load_state_dict(sd)
    for s, dd in degraded_tests.items():
        for (iid, _, _), (p, q) in zip(dd, S.scores(m, S.IDENT, dd, ssim=True)):
            rows.append([cell, s, method, iid, p, q])


def write(rows, name):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "set", "method", "image", "psnr_y", "ssim_y"])
        w.writerows(rows)


def short():
    ch, m0, m, sd0 = setup()
    fit, sel = S.load_set("fit"), S.load_set("select")
    tests = {s: S.load_set(s) for s in ("dev", "BSD100", "Urban100")}
    names = [f"{n}.{p}" for n in W3_SITES for p in ("weight", "bias")]
    rows, info = [], {}
    for cell, (sigma, noise) in S.CELLS.items():
        t0 = time.time()
        data = Patches(fit, sigma, noise)
        dfit, dsel = S.degraded(fit, "fit", sigma, noise), S.degraded(sel, "select", sigma, noise)
        R, sds = {}, {}
        w3, _ = w3_stored(cell, sd0)
        w3_timed(m, m0, sd0, fit, dfit, ch[cell]["methods"]["W3"])                       # warm-up
        re, sec = w3_timed(m, m0, sd0, fit, dfit, ch[cell]["methods"]["W3"])
        m.load_state_dict(re)
        R["W3"] = dict(fit_seconds=sec, select_recomputed=float(S.scores(m, S.IDENT, dsel)[:, 0].mean()), select_stored=ch[cell]["methods"]["W3"]["select"])
        log(cell, "W3", json.dumps(R["W3"]))

        def search(tag, start, lrs):
            best = None
            for lr in lrs:
                sd, i = train(m, start, None, data, SHORT, lr, dsel)
                log(cell, tag, json.dumps(i))
                R.setdefault(tag + "_search", []).append(i)
                if best is None or i["select"] > best[1]["select"]:
                    best = (sd, i)
            sds[tag], R[tag] = best
        search("FT-short", sd0, LR_FT)
        lr, per = R["FT-short"]["lr"], R["FT-short"]["seconds"] / SHORT
        n = max(1, int(sec / per))
        sds["FT-equal"], R["FT-equal"] = train(m, sd0, None, data, n, lr, dsel)
        log(cell, "FT-equal", json.dumps(R["FT-equal"]))
        sds["FT-same"], R["FT-same"] = train(m, sd0, names, data, SHORT, lr, dsel)
        log(cell, "FT-same", json.dumps(R["FT-same"]))
        search("W3+FT", w3, LR_W3)
        info[cell] = R
        json.dump(info, open(os.path.join(OUT, "short.json"), "w"), indent=1)            # fixed before the test sets are scored
        torch.save({k: {a: b.cpu() for a, b in v.items()} for k, v in sds.items()}, os.path.join(OUT, f"short_{cell}.pt"))
        dt = {s: S.degraded(d, s, sigma, noise) for s, d in tests.items()}
        for k, sd in sds.items():
            record(rows, m, cell, k, sd, dt)
        write(rows, "short.csv")
        log(cell, f"short done in {(time.time() - t0) / 60:.1f} min")
    log("SHORT ALL DONE")


def long():
    ch, m0, m, sd0 = setup()
    fit, sel = S.load_set("fit"), S.load_set("select")
    tests = {s: S.load_set(s) for s in ("dev", "BSD100", "Urban100")}
    sj = json.load(open(os.path.join(OUT, "short.json")))
    rows, info = [], {}
    for cell, (sigma, noise) in S.CELLS.items():
        t0 = time.time()
        sd, info[cell] = train(m, sd0, None, Patches(fit, sigma, noise), LONG, sj[cell]["FT-short"]["lr"],
                               S.degraded(sel, "select", sigma, noise), 1000, tag=f"{cell} FT-long")
        json.dump(info, open(os.path.join(OUT, "long.json"), "w"), indent=1)
        torch.save({a: b.cpu() for a, b in sd.items()}, os.path.join(OUT, f"long_{cell}.pt"))
        record(rows, m, cell, "FT-long", sd, {s: S.degraded(d, s, sigma, noise) for s, d in tests.items()})
        write(rows, "long.csv")
        log(cell, f"long done in {(time.time() - t0) / 60:.1f} min")
    log("LONG ALL DONE")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"check": check, "short": short, "long": long}[sys.argv[1]]()
