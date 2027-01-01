"""Seed variance and cost-limit sensitivity of the fixed recipe (protocol_log.md 2026-12-28, PLAN).
  python sr_sens.py run KEY.json SUBDIR
First session per pipeline (sr_net2.FIRST), network 1, the session's degrade.py (the search_D arm of the main round).
  seed1, seed2   RM.search with batch-sampling seed 1 / 2 in all six candidates and in the long run (seed 0 = stored search_D)
  lim0.5, lim2.0 the stored candidate rows of search_D (agent_<case>.json of the main round) re-picked with that limit; if the
                 pick differs from the stored one, the long run of the picked candidate (sampling seed 0); else same=True, no run
Test numbers go to sens_<pipeline>.json, not printed."""
import json, os, sys
import torch
import sr_main as M
import sr_keep as K
import sr_room as RM
import sr_main_conds as MC
import sr_net2 as N2
from sr_keep import A, S, I, FT, log

MAIN = "/hy-tmp/proj/results/sr_agent/main"
M.OUT = "/hy-tmp/proj/results/sr_agent/sens"
SEEDS, LIMITS = (1, 2), (0.5, 2.0)


def pick(rows, limit):
    ok = [i for i, r in enumerate(rows) if not r["failed"] and r["clean_loss"] <= limit]
    if ok:
        return max(ok, key=lambda i: rows[i]["gain"])
    return min((i for i, r in enumerate(rows) if not r["failed"]), key=lambda i: rows[i]["clean_loss"])


def search_seeded(m, sd0, mfit, fit, per, seed):
    rows = []
    for lr, n, parts in RM.CAND:
        sd, i = I.finetune(m, sd0, RM.Seeded(RM.mix(mfit, fit, n, parts), seed), RM.SHORT, lr, per)
        rows.append(dict(lr=lr, n=n, parts=parts, failed=sd is None, steps=i["steps"], **({} if sd is None else RM.val(m, sd0, sd, mfit, fit))))
        del sd
    b = RM.pick(rows)
    lr, n, parts = RM.CAND[b]
    sd, i = I.finetune(m, sd0, RM.Seeded(RM.mix(mfit, fit, n, parts), seed), RM.LONG, lr, per)
    assert sd is not None
    return sd, dict(rows=rows, picked=b, steps=i["steps"], val=RM.val(m, sd0, sd, mfit, fit))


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
        out = f"sens_{M.slug(name)}.json"
        if os.path.exists(os.path.join(M.OUT, out)):
            continue
        case = case_of[name]
        stored = json.load(open(os.path.join(MAIN, f"agent_{case}.json")))["info"]["search_D"]
        J = dict(cond=name, case=case, per=per, arms={}, info=dict(stored_picked=stored["picked"]))
        mfit = K.model_lr(case, os.path.join(sub, case, "degrade.py"), fit)
        src, ds = M.test_sets(fn)
        for seed in SEEDS:
            sd, J["info"][f"seed{seed}"] = search_seeded(m, sd0, mfit, fit, per, seed)
            J["arms"][f"seed{seed}"] = M.both(M.rrdb(m, sd), src, ds)
            del sd
            log(name, "seed", seed, "done | picked", J["info"][f"seed{seed}"]["picked"])
        for lim in LIMITS:
            b = pick(stored["rows"], lim)
            J["info"][f"lim{lim}"] = dict(picked=b, same=b == stored["picked"])
            if b != stored["picked"]:
                lr, n, parts = RM.CAND[b]
                sd, i = I.finetune(m, sd0, RM.FR.Pairs(RM.mix(mfit, fit, n, parts)), RM.LONG, lr, per)
                assert sd is not None
                J["info"][f"lim{lim}"].update(steps=i["steps"], val=RM.val(m, sd0, sd, mfit, fit))
                J["arms"][f"lim{lim}"] = M.both(M.rrdb(m, sd), src, ds)
                del sd
            log(name, "limit", lim, "picked", b, "same as stored" if b == stored["picked"] else "run")
        M.save(out, J)
        torch.cuda.empty_cache()
    log("SENS DONE")


if __name__ == "__main__":
    dict(run=run)[sys.argv[1]](*sys.argv[2:])
