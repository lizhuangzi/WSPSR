"""SR project, baseline asked for on 2026-12-25 (plan in protocol_log.md, fixed before the run): the blind network BSRNet,
fine-tuned on the same 20 target images by the self-supervised recipe of the `zssr` arm of sr_main.py (the target image is
the 'HR', its bicubic x4 reduction the input; all weights, FT_LR, ZS_SECONDS). BSRNet has the architecture of the edited
network, so the same model object and training routine are used; only the starting weights differ.
  arm bsr_m     BSRNet weights in our model object, no training (must reproduce the `bsrnet` arm of the blind round)
  arm bsr_self  fine-tuned on the 20 self-supervised pairs only
  arm bsr_mix   fine-tuned on 16 self-supervised pairs + 16 clean bicubic pairs (exactly the data of the zssr arm)
No interpolation, no selection: each arm is trained once and scored as it is. Test numbers go to the files only.
  python sr_bsrft.py selftest      loading check and a 20 s training on the first pipeline, validation images only
  python sr_bsrft.py run"""
import json, os, sys, time
import numpy as np
import torch
import sr_main as M
import sr_base as B
import sr_room as RM
import sr_ft_ref as FR
import sr_main_conds as MC
from sr_keep import A, S, I, FT, log
import sr_keep as KP
import sr_worst as W


def bsr_sd(m):
    net = B.load("bsrnet")
    sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    ref = m.state_dict()
    assert set(sd) == set(ref), (sorted(set(sd) ^ set(ref))[:6], len(sd), len(ref))
    assert all(sd[k].shape == ref[k].shape for k in sd)
    del net
    return {k: sd[k].to(ref[k].device, ref[k].dtype) for k in ref}


def run(zs=M.ZS_SECONDS, conds=None, tag="bsrft", test=True):
    import sr_shift_s0 as Z
    ch, m0, m, sd0 = FT.setup()
    sdb = bsr_sd(m)
    fit, sel = A.crop8(S.load_set("fit")), A.crop8(S.load_set("select")[:20])
    per = Z.step_time(m, sd0, fit)
    log("seconds per step", round(per, 4), "| validation PSNR on clean fit[40:50]: theta0 %.2f, BSRNet in our model %.2f" % (float(np.mean(W.sc(m, sd0, fit[40:50]))), float(np.mean(W.sc(m, sdb, fit[40:50])))))
    for name, desc, fn in (conds or MC.CONDITIONS):
        if os.path.exists(os.path.join(M.OUT, f"{tag}_{M.slug(name)}.json")):
            continue
        target = A.apply(fn, sel, "pilot")
        sp = M.self_pairs(target)
        if test:
            src, ds = M.test_sets(fn)
        J = dict(cond=name, per=per, arms={}, info={})
        if test:
            J["arms"]["bsr_m"] = dict(source=M.evaluate(M.rrdb(m, sdb), src))
        for arm, data in (("bsr_self", sp), ("bsr_mix", sp[:16] + fit[:16])):
            sd, i = I.finetune(m, sdb, FR.Pairs(data), zs, KP.FT_LR, per)
            J["info"][arm] = dict(steps=i["steps"], failed=sd is None, pairs=len(data))
            if sd is None:
                continue
            J["info"][arm]["val_clean_loss_vs_theta0"] = M.clean_loss(m, sd0, sd, fit)
            if test:
                J["arms"][arm] = M.both(M.rrdb(m, sd), src, ds)
            del sd
        if test:
            M.save(f"{tag}_{M.slug(name)}.json", J)
            log(name, "bsrft arms written", json.dumps({k: {x: y for x, y in v.items() if x in ("steps", "failed", "pairs")} for k, v in J["info"].items()}))
        else:
            log(name, "selftest", json.dumps(J["info"]))
        torch.cuda.empty_cache()
    log(tag.upper(), "DONE")


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        run(zs=20, conds=MC.CONDITIONS[:1], test=False)
    else:
        run()
