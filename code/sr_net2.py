"""SR project, second network (protocol_log.md 2026-12-19, plan frozen): does a session's degradation program carry over to
another architecture. Network 2 = SwinIR-M classical x4 (DF2K, bicubic), official weights. No agent.

  python sr_net2.py selftest             development kernel, fit / validation images only
  python sr_net2.py run KEY SUB          per pipeline: none2, search_D2 (the D of the pipeline's first complete session), true_search2

Recipes, times and the limit are those of sr_room (fixed for RRDB); nothing is tuned for SwinIR. Test numbers go to the result
files (net2_<slug>.json in the folder of the main-table round) and are not printed."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
import sr_main as M
import sr_keep as K
import sr_room as RM
import sr_ft_ref as FR
import sr_main_conds as MC
from sr_keep import A, S, I, C, log

W2 = "/hy-tmp/dl/swinir/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth"
import sr_blur_ft as _FT
FR.BATCH = _FT.BATCH = 8   # deviation logged 2026-12-20: batch halved (16 -> 8), SwinIR training does not fit in 24 GB at 16; patch 64 unchanged
FIRST = ("48ea", "d6cc", "bd5f", "0b88", "919f", "56da", "c72b", "73b4", "1b64", "eb3a")   # first complete session per pipeline, fixed in the plan


class Pad8(torch.nn.Module):
    """SwinIR needs sides that are multiples of its window (8): pad by reflection, run, cut the output back."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        h, w = x.shape[-2:]
        ph, pw = (-h) % 8, (-w) % 8
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        return self.net(x)[..., :4 * h, :4 * w]


def setup2():
    import spandrel
    d = spandrel.ModelLoader().load_from_file(W2)
    assert d.scale == 4
    m = Pad8(d.model).to(C.DEV).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, {k: v.clone() for k, v in m.state_dict().items()}


def step_time(m, sd0, fit):
    import sr_shift_s0 as Z
    return Z.step_time(m, sd0, fit)


def selftest():
    """Nothing here touches a pipeline of the round or a test image."""
    import sr_kmix_conds as KC
    m, sd0 = setup2()
    fit = A.crop8(S.load_set("fit"))
    val = fit[40:44]
    log("SwinIR parameters (M)", round(sum(v.numel() for v in m.parameters()) / 1e6, 2), "| keys", len(sd0))
    p0 = float(np.mean(M.evaluate(M.rrdb(m, sd0), val, False)["psnr"]))
    log("none2 on 4 clean validation images, PSNR-Y %.2f (RRDB on the same images: 38.42)" % p0)
    assert p0 > 37.0, "SwinIR does not give a sensible PSNR on clean input: stop before any pipeline of the round"
    x = torch.rand(1, 3, 61, 83, device=C.DEV)
    log("odd-sized input 61x83 ->", tuple(m(x).shape[-2:]))
    torch.cuda.reset_peak_memory_stats()
    per = step_time(m, sd0, fit)
    log("seconds per step %.4f, peak memory %.1f GB with the RRDB patch and batch (%d, %d)" % (per, torch.cuda.max_memory_allocated() / 2 ** 30, FR.PP, FR.BATCH))
    mo = dict((n, f) for n, d, f in KC.CONDITIONS)["none@k:motion_13_75"]
    tfit = A.apply(mo, fit, "fit")
    t0 = time.time()
    sd, info = RM.search(m, sd0, tfit, fit, per, 11, 33)
    v = RM.val(m, sd0, sd, tfit, fit)
    big = max(fit, key=lambda t: t[1].shape[0] * t[1].shape[1])
    torch.cuda.reset_peak_memory_stats()
    M.evaluate(M.rrdb(m, sd0), [big], True)
    log("short search on the development kernel: picked", info["picked"], "validation gain %.2f clean loss %.2f | %.0f s | largest fit image %s eval peak %.1f GB"
        % (v["gain"], v["clean_loss"], time.time() - t0, big[1].shape[:2], torch.cuda.max_memory_allocated() / 2 ** 30))
    log("SELFTEST DONE")


def run(keyfile, sub):
    key = json.load(open(keyfile))
    case_of = {key[c].split(":", 1)[1]: c for c in FIRST}
    assert len(case_of) == 10 and set(case_of) == {n for n, _, _ in MC.CONDITIONS}
    m, sd0 = setup2()
    fit = A.crop8(S.load_set("fit"))
    per = step_time(m, sd0, fit)
    log("seconds per step", round(per, 4))
    for name, desc, fn in MC.CONDITIONS:
        out = f"net2_{M.slug(name)}.json"
        if os.path.exists(os.path.join(M.OUT, out)):
            continue
        case = case_of[name]
        src, ds = M.test_sets(fn)
        J = dict(cond=name, case=case, per=per, arms={}, info={})
        J["arms"]["none2"] = M.both(M.rrdb(m, sd0), src, ds)
        try:
            mfit = K.model_lr(case, os.path.join(sub, case, "degrade.py"), fit)
        except Exception as e:
            mfit, J["info"]["D"] = None, dict(failed=repr(e)[:300])
        if mfit is not None:
            sd, J["info"]["search_D2"] = RM.search(m, sd0, mfit, fit, per, RM.SHORT, RM.LONG)
            J["arms"]["search_D2"] = M.both(M.rrdb(m, sd), src, ds)
            del sd
        sd, J["info"]["true_search2"] = RM.search(m, sd0, A.apply(fn, fit, "fit"), fit, per, RM.SHORT, RM.LONG)
        J["arms"]["true_search2"] = M.both(M.rrdb(m, sd), src, ds)
        del sd
        M.save(out, J)
        log(name, "net2 arms written:", sorted(J["arms"]), {k: v for k, v in J["info"].items() if "failed" in v})
        torch.cuda.empty_cache()
    log("NET2 DONE")


if __name__ == "__main__":
    dict(selftest=selftest, run=run)[sys.argv[1]](*sys.argv[2:])
