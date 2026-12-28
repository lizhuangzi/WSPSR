"""SR main table, added control (protocol_log.md 2026-12-21): the fixed back-end of search_D fed with a kernel-only
degradation taken from the released DCLS estimator instead of the agent's program. Same 20 target LR images, same edit.

  python sr_dk.py selftest   development kernels only: orientation and gate per setting -> META; short run of the path
  python sr_dk.py run        ten pipelines; writes dk_<pipeline>.json (test numbers are not printed)
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
import sr_main as M
import sr_room as RM
import sr_base as B
import sr_main_conds as MC
from sr_keep import A, S, FT, C, log

SET = ("dcls1", "dcls2")
META = M.OUT + "_selftest/dk_orient.json"
GATE = 1.0


@torch.no_grad()
def kernel(net, target):
    """Mean over the target LR images of the estimator's kernel, renormalised. (ks, ks) on the device."""
    k = torch.stack([net.Estimator(C.t(lr)[None])[0, 0] for _, _, lr in target]).mean(0)
    return k / k.sum()


@torch.no_grad()
def degrade(lr, k, flip):
    """uint8 bicubic LR (h, w, 3) -> uint8 (h, w, 3): the LR filtered with the kernel, replicate padding."""
    x = torch.from_numpy(lr).to(C.DEV).float().permute(2, 0, 1)[:, None]
    p = k.shape[-1] // 2
    y = F.conv2d(F.pad(x, (p, p, p, p), "replicate"), (k.flip([0, 1]) if flip else k)[None, None])
    assert y.shape[-2:] == x.shape[-2:]
    return y[:, 0].permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()


def psnr8(a, b):
    return float(10 * np.log10(255.0 ** 2 / max(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2), 1e-12)))


def pairs(fit, k, flip):
    return [(iid, hr, degrade(lr, k, flip)) for iid, hr, lr in fit]


def run(short=RM.SHORT, long=RM.LONG, conds=None, tag="dk", sets=None):
    import sr_shift_s0 as Z
    meta = json.load(open(META))
    use = [s for s in SET if meta[s]["ok"]]
    log("settings that passed the gate:", use)
    if not use:
        raise SystemExit("no setting passed the gate: the control is not feasible in this form")
    ch, m0, m, sd0 = FT.setup()
    fit, sel = A.crop8(S.load_set("fit")), A.crop8(S.load_set("select")[:20])
    per = Z.step_time(m, sd0, fit)
    log("seconds per step", round(per, 4))
    for name, desc, fn in (conds or MC.CONDITIONS):
        if os.path.exists(os.path.join(M.OUT, f"{tag}_{M.slug(name)}.json")):
            continue
        src, ds = sets(fn) if sets else M.test_sets(fn)
        target = A.apply(fn, sel, "pilot")
        J = dict(cond=name, per=per, arms={}, info={})
        for s in use:
            net = B.load(s)
            k = kernel(net, target)
            del net
            torch.cuda.empty_cache()
            mfit = pairs(fit, k, meta[s]["flip"])
            sd, info = RM.search(m, sd0, mfit, fit, per, short, long)
            J["info"]["search_" + s] = dict(info, flip=meta[s]["flip"], kernel=k.cpu().tolist())
            J["arms"]["search_" + s] = M.both(M.rrdb(m, sd), src, ds)
            del sd
        M.save(f"{tag}_{M.slug(name)}.json", J)
        log(name, "dk arms written:", sorted(J["arms"]))
        torch.cuda.empty_cache()
    log(tag.upper(), "DONE")


def selftest():
    """Development kernels and fit / select images only."""
    import sr_kmix_conds as KC
    cond = dict((n, f) for n, d, f in KC.CONDITIONS)
    fit, sel = A.crop8(S.load_set("fit")), A.crop8(S.load_set("select")[:20])
    names, meta = ("none@k:iso_2.6", "none@k:ell_7_5", "none@k:motion_13_75"), {}
    for s in SET:
        net, res = B.load(s), {}
        for cn in names:
            k = kernel(net, A.apply(cond[cn], sel, "pilot"))
            true = A.apply(cond[cn], fit[40:44], "fit")
            res[cn] = dict(bicubic=float(np.mean([psnr8(f[2], t[2]) for f, t in zip(fit[40:44], true)])),
                           **{o: float(np.mean([psnr8(degrade(f[2], k, o == "flipped"), t[2]) for f, t in zip(fit[40:44], true)]))
                              for o in ("asis", "flipped")})
            peak = np.unravel_index(int(k.argmax()), k.shape)
            log(s, cn, {a: round(b, 2) for a, b in res[cn].items()}, "| kernel", tuple(k.shape), "peak at", tuple(int(v) for v in peak), "peak value %.4f" % float(k.max()))
        flip = sum(res[c]["flipped"] for c in names[:2]) > sum(res[c]["asis"] for c in names[:2])
        g = res[names[0]]["flipped" if flip else "asis"] - res[names[0]]["bicubic"]
        meta[s] = dict(flip=bool(flip), ok=bool(g >= GATE), gate_margin=g, res=res)
        log(s, "orientation:", "flipped" if flip else "as is", "| gate margin on iso_2.6 %.2f dB ->" % g, "USED" if g >= GATE else "DROPPED")
        del net
    os.makedirs(os.path.dirname(META), exist_ok=True)
    json.dump(meta, open(META, "w"))
    if not any(v["ok"] for v in meta.values()):
        raise SystemExit("no setting passed the gate")
    t0 = time.time()
    mo = cond["none@k:ell_7_5"]
    small = lambda fn: (A.apply(fn, fit[44:47], "fit"), {"BSD100_HR": fit[47:49], "Set5_HR": fit[49:50]})
    M.OUT = M.OUT + "_selftest"
    tag = "dkst%d" % int(t0)
    run(short=11, long=33, conds=[("dev_ell_7_5", "", mo)], tag=tag, sets=small)
    J = json.load(open(os.path.join(M.OUT, tag + "_dev_ell_7_5.json")))
    ch, m0, m, sd0 = FT.setup()
    n0 = np.mean(M.evaluate(M.rrdb(m, sd0), small(mo)[0], False)["psnr"])
    log("short run on a development kernel, 3 fit images: none %.2f |" % n0, {a: round(float(np.mean(v["source"]["psnr"])), 2) for a, v in J["arms"].items()},
        "| %.0f s" % (time.time() - t0))
    log("SELFTEST OK")


if __name__ == "__main__":
    dict(selftest=selftest, run=run)[sys.argv[1]](*sys.argv[2:])
