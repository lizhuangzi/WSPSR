"""SR project, "gain on the source under a limit on the loss on bicubic input" (protocol_log.md 2026-12-15, part 6).

Baselines for the agent-written edits, all made with the SAME stage-1 model of the pipeline the agents get:
  scale    the routine (26 convolutions, 16 pairs), its change of the weights multiplied by a in A_GRID.
  replay   the routine solved on the model-made pairs AND on the bicubic pairs of the same images (weight w in W_GRID on the
           bicubic normal equations), then scaled by a in A_GRID.   (w = 0 is `scale`.)
  ft       fine-tuning of all weights (Adam, L1) for FT_SECONDS on model-made and bicubic pairs in equal number, then scaled.
Selection on validation images (fit images 40..49: model-made LR and bicubic LR), never on dev: the point with the best
validation PSNR on model-made input among those whose loss on bicubic validation input is at most LIMIT dB.

  python sr_keep.py selftest      development kernel motion_11_135 as "the model": w = 0, a = 1 equals the routine; table on validation.
  python sr_keep.py closed KEY    once: scale and replay per condition (KEY: {stage-2 case: condition}; the model is
                                  root/km2sub/<case>/degrade.py), every grid point on dev (true pipeline) and on clean dev.
  python sr_keep.py ft KEY        once: the fine-tuning baseline. Run alone on the GPU (its budget is wall time).
  python sr_keep.py agent KEY     once: the agents' own weights on their condition and on clean dev.
"""
import json, os, shutil, subprocess, sys
import numpy as np
import torch
import sr_common as C
import sr_blur_small as S
import sr_blur_ft as FT
import sr_agent_r1 as A
import sr_inst_curve as I
import sr_auth as AU

R = I.R
OUT, P = "/hy-tmp/proj/results/sr_agent/keep", "/hy-tmp/pilot"
LIMIT, A_GRID, W_GRID, FT_SECONDS, FT_LR = 1.0, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], [0.0, 0.5, 1.0, 2.0, 8.0], 1200, 3e-4
log = S.log
DRIVER = """import numpy as np
import resolve as R, _degrade as D
out = [D.degrade(np.ascontiguousarray(h[:h.shape[0] // 8 * 8, :h.shape[1] // 8 * 8])) for h in R.fit_hr()[:50]]
np.savez("work/_deg50.npz", *out)
"""


def model_lr(case, src, fit):
    """LR of the 50 fit images under the stage-1 degrade.py, computed as the case user (as sr_agent_r1.agent_lr, 50 images)."""
    d = os.path.join(P, "cases", case)
    shutil.copy(src, os.path.join(d, "work", "_degrade.py"))
    open(os.path.join(d, "work", "_driver50.py"), "w").write(DRIVER)
    for f in ("_degrade.py", "_driver50.py"):
        subprocess.run(["chown", "u" + case, os.path.join(d, "work", f)], check=True)
    r = subprocess.run(["runuser", "-u", "u" + case, "--", "env", f"HOME={d}", f"PYTHONPATH={P}/shared", "timeout", "1800", "python", "work/_driver50.py"],
                       cwd=d, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]
    z = np.load(os.path.join(d, "work", "_deg50.npz"))
    lrs = [z[f"arr_{i}"] for i in range(len(fit))]
    assert all(l.shape == f[2].shape and l.dtype == np.uint8 for f, l in zip(fit, lrs))
    return [(iid, hr, l) for (iid, hr, _), l in zip(fit, lrs)]


def _pair(G, B, w):
    G2, B2 = torch.zeros_like(G), torch.zeros_like(B)
    return (G2, B2), lambda: (G.add_(w * G2), B.add_(w * B2))


def resolve_replay(net, net0, xd, xc, ys, w):
    """sr_inst_curve.resolve_sites("all") with the bicubic pairs of the same images added to every solve with weight w:
    on bicubic input the edited network is asked to give what the original gives."""
    lam = I.LAM
    conv = net.model[0]
    G, B = R._new(3, 64)
    (G2, B2), merge = _pair(G, B, w)
    for a, c in zip(xd, xc):
        t = net0.model[0](c)
        R._gram(G, B, a, (t - conv(a))[0])
        if w:
            R._gram(G2, B2, c, (t - conv(c))[0])
    merge()
    R._add(conv, R._solve(G, B, lam))
    sub, sub0 = net.model[1].sub, net0.model[1].sub
    fd, fe, fc = [net.model[0](a) for a in xd], [net.model[0](c) for c in xc], [net0.model[0](c) for c in xc]
    cd, ce, cc = list(fd), list(fe), list(fc)
    for i in range(23):
        conv, box = sub[i].RDB3.conv5[0], {}
        hook = conv.register_forward_hook(lambda mod, inp, out: box.update(z=inp[0]))
        G, B = R._new(conv.in_channels, 64)
        (G2, B2), merge = _pair(G, B, w)
        for j in range(len(cd)):
            cc[j] = sub0[i](cc[j])
            out = sub[i](cd[j])
            R._gram(G, B, box["z"], (cc[j] - out)[0])
            if w:
                out = sub[i](ce[j])
                R._gram(G2, B2, box["z"], (cc[j] - out)[0])
        hook.remove()
        merge()
        R._add(conv, R._solve(G, B, lam), gain=0.04)
        for j in range(len(cd)):
            cd[j], ce[j] = sub[i](cd[j]), sub[i](ce[j])
    conv = sub[23]
    G, B = R._new(64, 64)
    (G2, B2), merge = _pair(G, B, w)
    for j in range(len(cd)):
        t = fc[j] + sub0[23](cc[j])
        R._gram(G, B, cd[j], (t - (fd[j] + conv(cd[j])))[0])
        if w:
            R._gram(G2, B2, ce[j], (t - (fe[j] + conv(ce[j])))[0])
    merge()
    R._add(conv, R._solve(G, B, lam))
    del fd, fe, fc, cd, ce, cc
    conv, box = net.model[10], {}
    hook = conv.register_forward_hook(lambda mod, inp, out: box.update(z=inp[0]))
    G, B = R._new(conv.in_channels, 3)
    (G2, B2), merge = _pair(G, B, w)
    for a, c, yy in zip(xd, xc, ys):
        out = net(a)[0]
        R._gram(G, B, box["z"], yy - out)
        if w:
            out = net(c)[0]
            R._gram(G2, B2, box["z"], yy - out)
    hook.remove()
    merge()
    R._add(conv, R._solve(G, B, lam))


def replay(m, m0, sd0, fit, dfit, w):
    m.load_state_dict(sd0)
    xd, xc, ys = S.fit_inputs(S.IDENT, dfit, fit)
    resolve_replay(m, m0, xd, xc, ys, w)
    sd = I.clone(m)
    del xd, xc, ys
    torch.cuda.empty_cache()
    return sd


def scaled(sd, sd0, a):
    return {k: (sd0[k] + a * (sd[k] - sd0[k])) if sd0[k].is_floating_point() else sd[k] for k in sd0}


def family(m, sd, sd0, tag, sets):
    """Every scale of one edited state dict on the named sets: [{tag, a, <set>: PSNR}]."""
    rows = []
    for a in A_GRID:
        s = scaled(sd, sd0, a)
        rows.append(dict(tag=tag, a=a, **{n: float(I.score(m, s, d).mean()) for n, d in sets.items()}))
    return rows


def pick(rows, base_clean):
    """Best validation PSNR on model-made input among the points within LIMIT on bicubic validation input (None if none)."""
    ok = [r for r in rows if base_clean - r["val_clean"] <= LIMIT]
    return max(ok, key=lambda r: r["val_model"]) if ok else None


def _data(case, spec, allfit, dev):
    mfit = model_lr(case, os.path.join(P, "root", "km2sub", case, "degrade.py"), allfit)
    fn = AU.fn_of(spec)
    return mfit, dict(val_model=mfit[40:50], val_clean=allfit[40:50], dev=A.apply(fn, dev, "dev"), dev_clean=dev)


def selftest():
    import sr_kmix_conds as KC
    ch, m0, m, sd0 = FT.setup()
    allfit = A.crop8(S.load_set("fit"))
    fn = KC.CC._plain(KC.kbase(KC.k_motion(11, 135)))
    mfit = A.apply(fn, allfit, "fit")
    sets = dict(val_model=mfit[40:50], val_clean=allfit[40:50])
    ref = I.edit(m, m0, sd0, allfit[:16], mfit[:16], 16, "all")[0]
    base = {n: float(I.score(m, sd0, d).mean()) for n, d in sets.items()}
    log("none", json.dumps(base))
    for w in W_GRID:
        sd = replay(m, m0, sd0, allfit[:16], mfit[:16], w)
        if w == 0:
            log("w = 0 against the routine: max |dw| %.2e" % max(float((sd[k] - ref[k]).abs().max()) for k in sd0))
        rows = family(m, sd, sd0, f"w{w:g}", sets)
        log(f"w {w:g}", " ".join(f"a{r['a']:g}:{r['val_model']:.2f}/{base['val_clean'] - r['val_clean']:.2f}" for r in rows), "| pick", json.dumps(pick(rows, base["val_clean"])))


def closed(keyfile):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "closed.json")
    assert not os.path.exists(path), "once"
    key = json.load(open(keyfile))
    ch, m0, m, sd0 = FT.setup()
    allfit, dev, res = A.crop8(S.load_set("fit")), A.crop8(S.load_set("dev")), {}
    for case, spec in key.items():
        mfit, sets = _data(case, spec, allfit, dev)
        base = {n: float(I.score(m, sd0, d).mean()) for n, d in sets.items()}
        rows = []
        for w in W_GRID:
            rows += family(m, replay(m, m0, sd0, allfit[:16], mfit[:16], w), sd0, f"w{w:g}", sets)
        J = dict(cond=spec, none=base, rows=rows, scale=pick([r for r in rows if r["tag"] == "w0"], base["val_clean"]),
                 replay=pick([r for r in rows if r["tag"] != "w0"], base["val_clean"]), best=pick(rows, base["val_clean"]))
        res[case] = J
        log(case, spec, json.dumps({k: J[k] for k in ("none", "scale", "replay", "best")}))
        json.dump(res, open(path + ".part", "w"), indent=1)
    os.replace(path + ".part", path)
    log("KEEP CLOSED DONE")


def ft(keyfile):
    import sr_ft_ref as FR
    import sr_shift_s0 as Z
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "ft.json")
    assert not os.path.exists(path), "once"
    key = json.load(open(keyfile))
    ch, m0, m, sd0 = FT.setup()
    allfit, dev, res = A.crop8(S.load_set("fit")), A.crop8(S.load_set("dev")), {}
    per = Z.step_time(m, sd0, allfit)
    log("step seconds", round(per, 4))
    for case, spec in key.items():
        mfit, sets = _data(case, spec, allfit, dev)
        base = {n: float(I.score(m, sd0, d).mean()) for n, d in sets.items()}
        sd, info = I.finetune(m, sd0, FR.Pairs(mfit[:16] + allfit[:16]), FT_SECONDS, FT_LR, per)
        J = dict(cond=spec, none=base, steps=info["steps"], seconds=info["seconds"], failed=sd is None)
        if sd is not None:
            J["rows"] = family(m, sd, sd0, "ft", sets)
            J["ft"] = pick(J["rows"], base["val_clean"])
        res[case] = J
        log(case, spec, json.dumps({k: v for k, v in J.items() if k != "rows"}))
        json.dump(res, open(path + ".part", "w"), indent=1)
        del sd
        torch.cuda.empty_cache()
    os.replace(path + ".part", path)
    log("KEEP FT DONE")


def agent(keyfile):
    import sr_direct as D
    D.OUT = OUT
    D.agent(keyfile)


if __name__ == "__main__":
    dict(selftest=selftest, closed=closed, ft=ft, agent=agent)[sys.argv[1]](*sys.argv[2:])
