"""SR project, part 7 (protocol_log.md 2026-12-16): false triggers of adapted networks on ordinary (bicubic) images.
Models per condition: the two agent-written edits of part 6; ft (sr_keep.ft settings, full strength); ft_match (ft scaled
to the agents' mean gain on model-made validation images); ft_aug (ft whose bicubic half also holds tone-changed originals);
closed (routine with bicubic pairs, the point picked in part 6). Commands: selftest | train | score."""
import json, os, sys
import numpy as np
import torch
import sr_keep as K
from sr_keep import A, S, I, FT, C, AU, log

OUT, WD, D = "/hy-tmp/proj/results/sr_agent/worst", "/hy-tmp/iqa_edit/worst", os.path.join(C.DATA)
ROOT = "/hy-tmp/pilot/root"


def tone(hr, kind, p):
    x = hr.astype(np.float64)
    y = {"lift": lambda: p + (255 - p) * x / 255, "range": lambda: 16 + 219 * x / 255, "gamma": lambda: 255 * (x / 255) ** p,
         "contrast": lambda: p[1] + p[0] * (x - p[1])}[kind]()
    return np.clip(np.round(y), 0, 255).astype(np.uint8)


def folder(d):
    out = []
    for n in sorted(os.listdir(os.path.join(D, d))):
        hr = C._rgb(os.path.join(D, d, n))
        hr = np.ascontiguousarray(hr[:hr.shape[0] // 8 * 8, :hr.shape[1] // 8 * 8])
        out.append((d + "/" + n, hr, C.matlab_down(hr)))
    return out


def sets():
    names = ["BSD100_HR", "Urban100_HR", "Manga109_HR", "Set5_HR", "Set14_HR"]
    s = {n: folder(n) for n in names}
    assert [len(s[n]) for n in names] == [100, 100, 109, 5, 14], [len(s[n]) for n in names]
    for tag, kind, p in (("stress_range", "range", None), ("stress_dark", "gamma", 2.5), ("stress_flat", "contrast", (0.5, 128.0))):
        s[tag] = [(i, h, C.matlab_down(h)) for i, h in ((i, tone(hr, kind, p)) for i, hr, _ in s["BSD100_HR"])]
    return s


def aug(fit):
    """Per image: the original and three tone-changed originals (raised black, darkened, reduced contrast)."""
    rng, out = np.random.RandomState(7), []
    for iid, hr, lr in fit:
        out.append((iid, hr, lr))
        for kind, p in (("lift", rng.uniform(5, 40)), ("gamma", rng.uniform(1.5, 3.0)), ("contrast", (rng.uniform(0.4, 0.9), rng.uniform(60, 190)))):
            h = tone(hr, kind, p)
            out.append((iid, h, C.matlab_down(h)))
    return out


def sc(m, sd, d):
    return [float(v) for v in I.score(m, sd, d)]


def selftest():
    ch, m0, m, sd0 = FT.setup()
    for n, d in sets().items():
        log(n, len(d), "original network, PSNR-Y %.2f" % np.mean(sc(m, sd0, d)))


def agents_of(case):
    frm = json.load(open(os.path.join(ROOT, "from_kp.json")))
    return [a for a in frm if frm[a] == case]


def agent_sd(a, sd0):
    raw = torch.load(os.path.join(K.P, "cases", a, "submission", "edited.pt"), map_location=C.DEV, weights_only=True)
    return {k: raw[k].to(sd0[k].dtype) for k in sd0}


def train():
    import sr_ft_ref as FR
    import sr_shift_s0 as Z
    os.makedirs(WD, exist_ok=True), os.makedirs(OUT, exist_ok=True)
    key, best = json.load(open(os.path.join(ROOT, "key_km2.json"))), json.load(open(os.path.join(K.OUT, "closed.json")))
    ch, m0, m, sd0 = FT.setup()
    fit = A.crop8(S.load_set("fit"))
    per, ac = Z.step_time(m, sd0, fit), aug(fit[:16])
    for case in key:
        if os.path.exists(f"{OUT}/train_{case}.json"):
            continue
        mfit = K.model_lr(case, os.path.join(ROOT, "km2sub", case, "degrade.py"), fit)
        val = lambda sd: float(np.mean(sc(m, sd, mfit[40:50])))
        J, b = dict(cond=key[case], none=val(sd0)), best[case]["best"]
        J["agents"] = {a: val(agent_sd(a, sd0)) for a in agents_of(case)}
        ft, i1 = I.finetune(m, sd0, FR.Pairs(mfit[:16] + fit[:16]), K.FT_SECONDS, K.FT_LR, per)
        fa, i2 = I.finetune(m, sd0, FR.Pairs(mfit[:16] * 4 + ac), K.FT_SECONDS, K.FT_LR, per)
        assert ft is not None and fa is not None
        goal, lo, hi = float(np.mean(list(J["agents"].values()))), 0.0, 1.0
        J["ft"], J["ft_aug"], J["steps"] = val(ft), val(fa), [i1["steps"], i2["steps"]]
        if J["ft"] <= goal:
            lo = 1.0
        else:
            for _ in range(9):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if val(K.scaled(ft, sd0, mid)) < goal else (lo, mid)
        J["match_a"], sm = lo, K.scaled(ft, sd0, lo)
        J["ft_match"] = val(sm)
        cl = K.scaled(K.replay(m, m0, sd0, fit[:16], mfit[:16], float(b["tag"][1:])), sd0, b["a"])
        J["closed"], J["closed_part6"] = val(cl), b["val_model"]
        for t, sd in (("ft", ft), ("ft_match", sm), ("ft_aug", fa), ("closed", cl)):
            torch.save(sd, f"{WD}/{case}_{t}.pt")
        json.dump(J, open(f"{OUT}/train_{case}.json", "w"), indent=1)
        log(case, json.dumps(J))
        del ft, fa, sm, cl
        torch.cuda.empty_cache()
    log("TRAIN DONE")


def score():
    path = f"{OUT}/score.json"
    assert not os.path.exists(path), "once"
    key = json.load(open(os.path.join(ROOT, "key_km2.json")))
    ch, m0, m, sd0 = FT.setup()
    ds = sets()
    res = dict(ids={n: [i for i, _, _ in d] for n, d in ds.items()}, none={n: sc(m, sd0, d) for n, d in ds.items()}, cond={})
    for case, spec in key.items():
        src = A.apply(AU.fn_of(spec), ds["BSD100_HR"] + ds["Urban100_HR"], "worst")
        J = dict(cond=spec, none_source=sc(m, sd0, src), models={})
        M = {f"agent_{a}": (lambda a=a: agent_sd(a, sd0)) for a in agents_of(case)}
        M.update({t: (lambda t=t: torch.load(f"{WD}/{case}_{t}.pt", map_location=C.DEV, weights_only=True)) for t in ("ft", "ft_match", "ft_aug", "closed")})
        for t, get in M.items():
            sd = get()
            J["models"][t] = dict({n: sc(m, sd, d) for n, d in ds.items()}, source=sc(m, sd, src))
        res["cond"][case] = J
        json.dump(res, open(path + ".part", "w"))
        log(case, "scored")
    os.replace(path + ".part", path)
    log("SCORE DONE")


if __name__ == "__main__":
    dict(selftest=selftest, train=train, score=score)[sys.argv[1]]()
