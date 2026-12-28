"""Equal-cost comparison (protocol_log.md 2026-12-22): the fixed recipe with the session's degrade.py, scaled back in
weight space until its clean loss on the validation images is no higher than the session's own weights.
  python sr_eq.py run KEY.json SUBDIR        one session per pipeline (sr_net2.FIRST), network 1
Per pipeline: la = validation clean loss of the session's weights (fit[40:50], trimmed mean, as in the recipe search);
sd = RM.search with the session's D (a fresh run of search_D); for a in A_GRID the weights sd0 + a (sd - sd0) and their
validation clean loss and validation gain on model-made input; a* = the largest a with clean loss <= la (the smallest a
if none, flagged). Arms on the test sets: eq (a*), full (a = 1). Test numbers go to eq_<pipeline>.json, not printed."""
import json, os, sys
import numpy as np
import torch
import sr_main as M
import sr_keep as K
import sr_room as RM
import sr_worst as W
import sr_main_conds as MC
import sr_net2 as N2
from sr_keep import A, S, FT, log


def run(keyfile, sub):
    import sr_shift_s0 as Z
    key = json.load(open(keyfile))
    case_of = {key[c].split(":", 1)[1]: c for c in N2.FIRST}
    assert len(case_of) == 10 and set(case_of) == {n for n, _, _ in MC.CONDITIONS}
    ch, m0, m, sd0 = FT.setup()
    fit = A.crop8(S.load_set("fit"))
    per = Z.step_time(m, sd0, fit)
    log("seconds per step", round(per, 4))
    for name, desc, fn in MC.CONDITIONS:
        out = f"eq_{M.slug(name)}.json"
        if os.path.exists(os.path.join(M.OUT, out)):
            continue
        case = case_of[name]
        J = dict(cond=name, case=case, per=per, arms={}, info={})
        sda = W.agent_sd(case, sd0)
        la = M.clean_loss(m, sd0, sda, fit)
        del sda
        mfit = K.model_lr(case, os.path.join(sub, case, "degrade.py"), fit)
        sd, info = RM.search(m, sd0, mfit, fit, per, RM.SHORT, RM.LONG)
        curve = []
        for a in K.A_GRID:
            s = sd if a == 1.0 else K.scaled(sd, sd0, a)
            curve.append(dict(a=a, **RM.val(m, sd0, s, mfit, fit)))
            del s
        ok = [r["a"] for r in curve if r["clean_loss"] <= la]
        a_star = max(ok) if ok else K.A_GRID[0]
        J["info"] = dict(search=info, agent_val_clean_loss=la, curve=curve, a_star=a_star, matched=bool(ok))
        src, ds = M.test_sets(fn)
        J["arms"]["eq"] = M.both(M.rrdb(m, sd if a_star == 1.0 else K.scaled(sd, sd0, a_star)), src, ds)
        J["arms"]["full"] = M.both(M.rrdb(m, sd), src, ds)
        del sd
        M.save(out, J)
        log(name, "eq arms written | a*", a_star, "| matched", bool(ok), "| validation only: agent clean loss %.2f, curve clean loss" % la,
            [round(r["clean_loss"], 2) for r in curve])
        torch.cuda.empty_cache()
    log("EQ DONE")


if __name__ == "__main__":
    dict(run=run)[sys.argv[1]](*sys.argv[2:])
