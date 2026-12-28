"""SR project, part 8, step 0 (protocol_log.md 2026-12-17): is there room above the fixed fine-tuning?
Arms per condition, each trained from the original weights: true (fixed recipe, the 16 source LR made by the TRUE pipeline),
ft2 (fixed recipe, stage-1 model, another sampling seed), search (six recipes of 200 s on the stage-1 model, one picked on
validation, then 1200 s). The fixed recipe at seed 0 is the stored ft of part 7. Commands: selftest | train | score."""
import json, os, sys
import numpy as np
import torch
import sr_keep as K
import sr_worst as W
import sr_ft_ref as FR
from sr_keep import A, S, I, FT, C, AU, log

OUT, WD, ARMS = "/hy-tmp/proj/results/sr_agent/room", "/hy-tmp/iqa_edit/room", ("true", "ft2", "search")
# (learning rate, number of images, source parts per one clean part)
CAND = [(3e-4, 16, 1), (1e-4, 40, 1), (3e-4, 40, 1), (1e-3, 40, 1), (3e-4, 40, 3), (1e-3, 40, 3)]
SHORT, LONG = 200, 1200


class Seeded(FR.Pairs):
    """FR.Pairs with its own sampling seed (FT.train always passes a generator of seed 0)."""
    def __init__(self, data, seed):
        super().__init__(data)
        self.rng = np.random.RandomState(seed)

    def batch(self, rng, gen):
        return super().batch(self.rng, gen)


def trim(v):
    """Mean without the highest and the lowest value (10 validation images)."""
    return float(np.mean(np.sort(v)[1:-1]))


def mix(src, clean, n, parts):
    return src[:n] * parts + clean[:n]


def pick(rows):
    ok = [i for i, r in enumerate(rows) if not r["failed"] and r["clean_loss"] <= K.LIMIT]
    if ok:
        return max(ok, key=lambda i: rows[i]["gain"])
    return min((i for i, r in enumerate(rows) if not r["failed"]), key=lambda i: rows[i]["clean_loss"])


def val(m, sd0, sd, mfit, fit):
    g = np.array(W.sc(m, sd, mfit[40:50])) - np.array(W.sc(m, sd0, mfit[40:50]))
    l = np.array(W.sc(m, sd0, fit[40:50])) - np.array(W.sc(m, sd, fit[40:50]))
    return dict(gain=trim(g), clean_loss=trim(l))


def search(m, sd0, mfit, fit, per, short, long):
    rows = []
    for lr, n, parts in CAND:
        sd, i = I.finetune(m, sd0, FR.Pairs(mix(mfit, fit, n, parts)), short, lr, per)
        rows.append(dict(lr=lr, n=n, parts=parts, failed=sd is None, steps=i["steps"], **({} if sd is None else val(m, sd0, sd, mfit, fit))))
        log("  cand", json.dumps(rows[-1]))
        del sd
    b = pick(rows)
    lr, n, parts = CAND[b]
    sd, i = I.finetune(m, sd0, FR.Pairs(mix(mfit, fit, n, parts)), long, lr, per)
    assert sd is not None
    return sd, dict(rows=rows, picked=b, steps=i["steps"])


def selftest():
    import sr_kmix_conds as KC
    ch, m0, m, sd0 = FT.setup()
    fit = A.crop8(S.load_set("fit"))
    mfit = A.apply(KC.CC._plain(KC.kbase(KC.k_motion(11, 135))), fit, "fit")
    d = mix(mfit, fit, 16, 1)
    a, b, c, r = FR.Pairs(d), Seeded(d, 0), Seeded(d, 1), np.random.RandomState(0)
    x, y, z = a.batch(r, None)[0], b.batch(None, None)[0], c.batch(None, None)[0]
    log("seed 0 equals Pairs", bool(torch.equal(x, y)), "| seed 1 differs", not torch.equal(x, z))
    log("sizes", [len(mix(mfit, fit, n, p)) for _, n, p in CAND], "trim", trim([1, 2, 3, 100]))
    R = lambda g, l, f=False: dict(gain=g, clean_loss=l, failed=f)
    log("pick", pick([R(1, .5), R(3, 1.5), R(2, .9), dict(failed=True)]), pick([R(1, 2.5), R(3, 1.5)]), "(want 2 1)")
    sd, J = search(m, sd0, mfit, fit, 0.55, 22, 110)
    log("short search", json.dumps(dict(picked=J["picked"], steps=J["steps"])), json.dumps(val(m, sd0, sd, mfit, fit)))


def train():
    os.makedirs(WD, exist_ok=True), os.makedirs(OUT, exist_ok=True)
    key = json.load(open(os.path.join(W.ROOT, "key_km2.json")))
    ch, m0, m, sd0 = FT.setup()
    fit = A.crop8(S.load_set("fit"))
    for case, spec in key.items():
        if os.path.exists(f"{OUT}/train_{case}.json"):
            continue
        old = json.load(open(f"{W.OUT}/train_{case}.json"))
        per = LONG / old["steps"][0] * (1 - 1e-9)
        mfit = K.model_lr(case, os.path.join(W.ROOT, "km2sub", case, "degrade.py"), fit)
        tfit = A.apply(AU.fn_of(spec), fit, "fit")
        J, sds = dict(cond=spec, per=per), {}
        sds["true"], i = I.finetune(m, sd0, FR.Pairs(tfit[:16] + fit[:16]), LONG, K.FT_LR, per)
        assert sds["true"] is not None and i["steps"] == old["steps"][0], i
        sds["ft2"], i = I.finetune(m, sd0, Seeded(mfit[:16] + fit[:16], 1), LONG, K.FT_LR, per)
        assert sds["ft2"] is not None
        sds["search"], J["search_info"] = search(m, sd0, mfit, fit, per, SHORT, LONG)
        for t, sd in sds.items():
            J[t] = val(m, sd0, sd, mfit, fit)
            torch.save(sd, f"{WD}/{case}_{t}.pt")
        json.dump(J, open(f"{OUT}/train_{case}.json", "w"), indent=1)
        log(case, json.dumps(J))
        del sds, sd
        torch.cuda.empty_cache()
    log("TRAIN DONE")


def score():
    path = f"{OUT}/score.json"
    assert not os.path.exists(path), "once"
    key, old = json.load(open(os.path.join(W.ROOT, "key_km2.json"))), json.load(open(f"{W.OUT}/score.json"))
    ch, m0, m, sd0 = FT.setup()
    ds = {n: d for n, d in W.sets().items() if not n.startswith("stress")}
    assert np.allclose(W.sc(m, sd0, ds["Set14_HR"]), old["none"]["Set14_HR"], atol=1e-3), "original network differs from part 7"
    res = {}
    for case, spec in key.items():
        src = A.apply(AU.fn_of(spec), ds["BSD100_HR"] + ds["Urban100_HR"], "worst")
        assert np.allclose(W.sc(m, sd0, src[:5]), old["cond"][case]["none_source"][:5], atol=1e-3), "source images differ from part 7"
        res[case] = dict(cond=spec, models={})
        for t in ARMS:
            sd = torch.load(f"{WD}/{case}_{t}.pt", map_location=C.DEV, weights_only=True)
            res[case]["models"][t] = dict({n: W.sc(m, sd, d) for n, d in ds.items()}, source=W.sc(m, sd, src))
        json.dump(res, open(path + ".part", "w"))
        log(case, "scored")
    os.replace(path + ".part", path)
    log("SCORE DONE")


if __name__ == "__main__":
    dict(selftest=selftest, train=train, score=score)[sys.argv[1]]()
