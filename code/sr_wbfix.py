"""Post-hoc test (plan in protocol_log.md, 2026-12-24 "SR white-balance diagnosis with the spurious tone step removed").
The fixed recipe search of sr_main.agents, run with an EDITED copy of a session's degrade.py (sub/case_<case>/degrade.py or sub/<case>/degrade.py).
No session weights are involved. Writes wbfix_<case>.json to a separate folder; the main result files are not touched.
  python sr_wbfix.py KEY.json SUBDIR
"""
import json, os, sys
import torch
import sr_main as M
from sr_main import K, RM, A, S, FT, log


def main(keyfile, sub):
    import sr_shift_s0 as Z
    M.OUT = "/hy-tmp/proj/results/sr_agent/wbfix"
    key = json.load(open(keyfile))
    ch, m0, m, sd0 = FT.setup()
    fit = A.crop8(S.load_set("fit"))
    per = Z.step_time(m, sd0, fit)
    for case in sorted(key):
        spec = key[case]
        if os.path.exists(os.path.join(M.OUT, f"wbfix_{case}.json")):
            continue
        src, ds = M.test_sets(K.AU.fn_of(spec))
        J = dict(cond=spec, per=per, arms={}, info={})
        mfit = K.model_lr(case, os.path.join(sub, case, "degrade.py"), fit)
        sd, J["info"]["search_D"] = RM.search(m, sd0, mfit, fit, per, RM.SHORT, RM.LONG)
        J["arms"]["none"] = M.both(M.rrdb(m, sd0), src, ds)
        J["arms"]["search_D"] = M.both(M.rrdb(m, sd), src, ds)
        del sd
        M.save(f"wbfix_{case}.json", J)
        log(case, "wbfix arms written:", sorted(J["arms"]))
        torch.cuda.empty_cache()
    log("WBFIX DONE")


if __name__ == "__main__":
    main(*sys.argv[1:])
