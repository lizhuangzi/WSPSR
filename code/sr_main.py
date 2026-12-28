"""SR project, main-table round (protocol_log.md 2026-12-18): arms that need no agent, on the ten pipelines of sr_main_conds.
Every arm is trained (if it trains) and evaluated in one pass; no weights are stored; test numbers are written to the result
files only and are not printed. The files are read once, by `tab`, after the agent arms are scored.

  python sr_main.py selftest   development kernel and development tone step, fit / validation images only
  python sr_main.py blind      none, BSRNet, DCLS setting 1 and 2, Real-ESRNet
  python sr_main.py agents KEY SUB [1]   after the audit: per session its weights, search_D and cmap_D (see agents())
  python sr_main.py base       true_search (recipe search of sr_room on pairs made by the TRUE pipeline: upper bound),
                               zssr (self-supervised pairs from the 20 target LR images), cmap_true (pointwise colour map
                               fitted with the true pipeline, in front of the unchanged network)
Per image: PSNR-Y, SSIM-Y, LPIPS (AlexNet), and PSNR-Y after a per-image polynomial colour alignment of the output to the HR.
"""
import json, os, sys, time
import numpy as np
import torch
import sr_keep as K
import sr_worst as W
import sr_room as RM
import sr_ft_ref as FR
import sr_base as B
import sr_main_conds as MC
from sr_keep import A, S, I, FT, C, log

OUT = "/hy-tmp/proj/results/sr_agent/main"
ZS_SECONDS, A_SET = 1200, (1.0, 0.75, 0.5, 0.25)
_LP = None


def align(out, hr):
    """Least-squares map of the output colours to the HR: per channel 1, r, g, b and their squares and cubes (10 terms)."""
    o = out.clamp(0, 1).double().reshape(3, -1).T
    X = torch.cat([torch.ones_like(o[:, :1]), o, o ** 2, o ** 3], 1)
    w = torch.linalg.lstsq(X.T @ X + 1e-8 * torch.eye(10, dtype=X.dtype, device=X.device), X.T @ hr.double().reshape(3, -1).T).solution
    return (X @ w).T.reshape(out.shape).float()


@torch.no_grad()
def evaluate(fwd, data, full=True):
    """fwd: (1, 3, h, w) in [0, 1] -> (1, 3, 4h, 4w). Returns per-image lists."""
    global _LP
    if _LP is None:
        import lpips
        _LP = lpips.LPIPS(net="alex", verbose=False).to(C.DEV).eval()
    r = dict(psnr=[], ssim=[], lpips=[], psnr_al=[])
    for iid, hr, lr in data:
        out, h = fwd(C.t(lr)[None])[0].float(), C.t(hr)
        r["psnr"].append(float(C.psnr_y(out, h)))
        if full:
            r["ssim"].append(float(C.ssim_y(out, h)))
            r["lpips"].append(float(_LP(out.clamp(0, 1)[None] * 2 - 1, h[None] * 2 - 1)))
            r["psnr_al"].append(float(C.psnr_y(align(out, h), h)))
    return r if full else dict(psnr=r["psnr"])


def rrdb(m, sd, pre=None):
    def fwd(x):
        m.load_state_dict(sd)
        return m(x if pre is None else pre(x))
    return fwd


def both(fwd, src, clean):
    return dict(source=evaluate(fwd, src), clean={n: evaluate(fwd, d, n == "BSD100_HR") for n, d in clean.items()})


def clean_loss(m, sd0, sd, fit):
    return RM.trim(np.array(W.sc(m, sd0, fit[40:50])) - np.array(W.sc(m, sd, fit[40:50])))


def scaled_under_limit(m, sd0, sd, fit):
    for a in A_SET:
        s = sd if a == 1.0 else K.scaled(sd, sd0, a)
        l = clean_loss(m, sd0, s, fit)
        if l <= K.LIMIT:
            return s, a, l
    return s, a, l


def self_pairs(target):
    """[(id, target LR cropped to multiples of 16, its MATLAB-bicubic x4 reduction)]: the target image is the 'HR'."""
    out = []
    for iid, _, lr in target:
        t = np.ascontiguousarray(lr[:lr.shape[0] // 16 * 16, :lr.shape[1] // 16 * 16])
        out.append((iid, t, C.matlab_down(t)))
    return out


class CMap(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(3, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 3))
        torch.nn.init.zeros_(self.f[-1].weight), torch.nn.init.zeros_(self.f[-1].bias)

    def forward(self, x):
        return (x + self.f(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)).clamp(0, 1)


def fit_cmap(pairs, steps=1500, seed=0):
    """Pointwise colour map g with g(pipeline LR) ~ bicubic LR of the same image. pairs: [(pipeline LR, bicubic LR)] uint8."""
    torch.manual_seed(seed)
    x = torch.cat([torch.from_numpy(a).reshape(-1, 3) for a, _ in pairs]).to(C.DEV).float() / 255
    y = torch.cat([torch.from_numpy(b).reshape(-1, 3) for _, b in pairs]).to(C.DEV).float() / 255
    g = CMap().to(C.DEV)
    opt = torch.optim.Adam(g.parameters(), 2e-3)
    gen = torch.Generator(device=C.DEV).manual_seed(seed)
    with torch.enable_grad():
        for i in range(steps):
            j = torch.randint(len(x), (65536,), generator=gen, device=C.DEV)
            loss = (x[j] + g.f(x[j]) - y[j]).abs().mean()
            opt.zero_grad(), loss.backward(), opt.step()
    for p in g.parameters():
        p.requires_grad_(False)
    return g.eval(), float(loss)


def test_sets(fn):
    ds = {n: d for n, d in W.sets().items() if not n.startswith("stress")}
    return (A.apply(fn, ds["BSD100_HR"] + ds["Urban100_HR"], "main") if fn else None), ds


def save(name, J):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    json.dump(J, open(p + ".part", "w"))
    os.replace(p + ".part", p)


def slug(n):
    return n.replace(":", "_")


def blind():
    ch, m0, m, sd0 = FT.setup()
    nets = {"none": rrdb(m, sd0)}
    for n in ("bsrnet", "dcls1", "dcls2"):
        net = B.load(n)
        nets[n] = lambda x, net=net: net(x)
    p = os.path.join(os.environ.get("IQA_STORE", "/hy-tmp/iqa_edit"), "sr_art", "w", "RealESRNet_x4plus.pth")  # on the server since an earlier stage
    assert os.path.exists(p), p
    if True:
        import spandrel
        net = B._eval(spandrel.ModelLoader().load_from_file(p).model)
        nets["realesrnet"] = lambda x, net=net: net(x)
    log("blind arms", list(nets))
    _, ds = test_sets(None)
    cl = {a: {n: evaluate(f, d, n == "BSD100_HR") for n, d in ds.items()} for a, f in nets.items()}
    for name, desc, fn in MC.CONDITIONS:
        if os.path.exists(os.path.join(OUT, f"blind_{slug(name)}.json")):
            continue
        src = A.apply(fn, ds["BSD100_HR"] + ds["Urban100_HR"], "main")
        save(f"blind_{slug(name)}.json", dict(cond=name, arms={a: dict(source=evaluate(f, src), clean=cl[a]) for a, f in nets.items()}))
        log(name, "blind arms written")
    log("BLIND DONE")


def base(short=RM.SHORT, long=RM.LONG, zs=ZS_SECONDS, conds=None, tag="base", sets=None):
    import sr_shift_s0 as Z
    ch, m0, m, sd0 = FT.setup()
    fit, sel = A.crop8(S.load_set("fit")), A.crop8(S.load_set("select")[:20])
    per = Z.step_time(m, sd0, fit)
    log("seconds per step", round(per, 4))
    for name, desc, fn in (conds or MC.CONDITIONS):
        if os.path.exists(os.path.join(OUT, f"{tag}_{slug(name)}.json")):
            continue
        src, ds = sets(fn) if sets else test_sets(fn)
        tfit, target = A.apply(fn, fit, "fit"), A.apply(fn, sel, "pilot")
        J = dict(cond=name, per=per, arms={}, info={})
        sd, J["info"]["true_search"] = RM.search(m, sd0, tfit, fit, per, short, long)
        J["arms"]["true_search"] = both(rrdb(m, sd), src, ds)
        del sd
        sp = self_pairs(target)
        sd, i = I.finetune(m, sd0, FR.Pairs(sp[:16] + fit[:16]), zs, K.FT_LR, per)
        assert sd is not None
        sd, a, l = scaled_under_limit(m, sd0, sd, fit)
        J["info"]["zssr"] = dict(steps=i["steps"], a=a, val_clean_loss=l)
        J["arms"]["zssr"] = both(rrdb(m, sd), src, ds)
        del sd
        g, loss = fit_cmap([(t[2], f[2]) for t, f in zip(tfit[:40], fit[:40])])
        J["info"]["cmap_true"] = dict(fit_loss=loss)
        J["arms"]["cmap_true"] = both(rrdb(m, sd0, g), src, ds)
        save(f"{tag}_{slug(name)}.json", J)
        log(name, "base arms written", json.dumps({k: {x: y for x, y in v.items() if x != "rows"} for k, v in J["info"].items()}))
        torch.cuda.empty_cache()
    log(tag.upper(), "DONE")


def agents(keyfile, sub, first_only=False):
    """Per session (case): its weights; the recipe search and the colour map made with ITS degrade.py (sub/<case>/degrade.py).
    Run after the audit. A missing or failing part is recorded, not repaired."""
    import sr_shift_s0 as Z
    key = json.load(open(keyfile))
    ch, m0, m, sd0 = FT.setup()
    fit = A.crop8(S.load_set("fit"))
    per = Z.step_time(m, sd0, fit)
    seen = set()
    for case in sorted(key):
        spec = key[case]
        if os.path.exists(os.path.join(OUT, f"agent_{case}.json")):
            seen.add(spec)
            continue
        src, ds = test_sets(K.AU.fn_of(spec))
        J = dict(cond=spec, per=per, arms={}, info={})
        try:
            sd = W.agent_sd(case, sd0)
            assert all(torch.isfinite(v).all() for v in sd.values())
            J["info"]["agent"] = dict(changed=K.AU.changed(sd, sd0)[0])
            J["arms"]["agent"] = both(rrdb(m, sd), src, ds)
            del sd
        except Exception as e:
            J["info"]["agent"] = dict(failed=repr(e)[:300])
        if not (first_only and spec in seen):
            try:
                mfit = K.model_lr(case, os.path.join(sub, case, "degrade.py"), fit)
            except Exception as e:
                mfit, J["info"]["D"] = None, dict(failed=repr(e)[:300])
            if mfit is not None:
                sd, J["info"]["search_D"] = RM.search(m, sd0, mfit, fit, per, RM.SHORT, RM.LONG)
                J["arms"]["search_D"] = both(rrdb(m, sd), src, ds)
                del sd
                g, loss = fit_cmap([(t[2], f[2]) for t, f in zip(mfit[:40], fit[:40])])
                J["info"]["cmap_D"] = dict(fit_loss=loss)
                J["arms"]["cmap_D"] = both(rrdb(m, sd0, g), src, ds)
        seen.add(spec)
        save(f"agent_{case}.json", J)
        log(case, "agent arms written:", sorted(J["arms"]), {k: v for k, v in J["info"].items() if "failed" in v})
        torch.cuda.empty_cache()
    log("AGENTS DONE")


def selftest():
    """Nothing here touches a pipeline of this round or a test image."""
    import sr_kmix_conds as KC
    ch, m0, m, sd0 = FT.setup()
    fit = A.crop8(S.load_set("fit"))
    val = fit[40:44]
    r = evaluate(rrdb(m, sd0), val)
    log("none on 4 clean validation images:", {k: round(float(np.mean(v)), 4) for k, v in r.items()}, "(aligned >= plain:", all(a >= b - 1e-6 for a, b in zip(r["psnr_al"], r["psnr"])), ")")
    for n in ("bsrnet", "dcls1"):
        net = B.load(n)
        log(n, "clean validation PSNR-Y %.2f" % np.mean(evaluate(lambda x: net(x), val, False)["psnr"]))
        del net
    lim = dict((n, f) for n, d, f in KC.CONDITIONS)["limited_range@k:aniso_3.0_1.2_100"]
    tf = A.apply(lim, fit, "fit")
    g, loss = fit_cmap([(t[2], f[2]) for t, f in zip(tf[:40], fit[:40])], steps=600)
    a, b = evaluate(rrdb(m, sd0), tf[40:44]), evaluate(rrdb(m, sd0, g), tf[40:44])
    log("development tone step (limited range): none psnr %.2f aligned %.2f | colour map psnr %.2f aligned %.2f | map loss %.4f"
        % (np.mean(a["psnr"]), np.mean(a["psnr_al"]), np.mean(b["psnr"]), np.mean(b["psnr_al"]), loss))
    mo = dict((n, f) for n, d, f in KC.CONDITIONS)["none@k:motion_13_75"]
    sel = A.crop8(S.load_set("select")[:20])
    sp = self_pairs(A.apply(mo, sel, "pilot"))
    log("self pairs:", len(sp), "smallest LR side", min(min(l.shape[:2]) for _, _, l in sp), "shapes ok", all(h.shape[0] == 4 * l.shape[0] and h.shape[1] == 4 * l.shape[1] for _, h, l in sp))
    t0 = time.time()
    small = lambda fn: (A.apply(fn, fit[44:47], "fit"), {"BSD100_HR": fit[47:49], "Set5_HR": fit[49:50]})
    global OUT
    OUT = OUT + "_selftest"
    base(short=11, long=33, zs=33, conds=[("dev_motion_13_75", "", mo)], tag="st%d" % int(t0), sets=small)
    J = json.load(open(os.path.join(OUT, "st%d_dev_motion_13_75.json" % int(t0))))
    n0 = np.mean(evaluate(rrdb(m, sd0), small(mo)[0], False)["psnr"])
    log("short run on the development kernel, 3 fit images: none %.2f |" % n0, {a: round(float(np.mean(v["source"]["psnr"])), 2) for a, v in J["arms"].items()},
        "| keys", sorted(J["arms"]["zssr"]["source"]), "| clean sets", {n: sorted(v) for n, v in J["arms"]["zssr"]["clean"].items()}, "| %.0f s" % (time.time() - t0))


def tab():
    raise SystemExit("written after the agent arms exist; the result files are read once")


if __name__ == "__main__":
    dict(selftest=selftest, blind=blind, base=base, tab=tab, agents=agents)[sys.argv[1]](*sys.argv[2:])
