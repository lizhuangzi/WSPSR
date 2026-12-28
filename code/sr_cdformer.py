"""SR project, further blind network asked for on 2026-12-25 (plan in protocol_log.md, fixed before the run): CDFormer
(Liu et al., CVPR 2024), released x4 weights for the isotropic and the anisotropic+noise setting.
The network code is the repository's own model/ package (I2-Multimedia-Lab/CDFormer, MIT), copied unchanged to
/hy-tmp/dl/cdformer/model after reading; only model/cdformer.py and what it imports is used (inference path: the
degradation representation is sampled by the 4-step diffusion from the LR image alone, then the transformer restores).
Inputs and outputs of the released model are in 0..255; the HR argument is not used in this path (the LR is passed).
The sampling noise is seeded per image so that a run can be repeated.
  python sr_cdformer.py selftest     loading (all but the unused HR encoder) and clean validation PSNR, validation images only
  python sr_cdformer.py run          clean sets and the ten pipelines; test numbers go to the files only"""
import json, os, sys, types
import numpy as np
import torch
import sr_main as M
import sr_main_conds as MC
import sr_worst as W
from sr_keep import A, S, FT, log
import sr_common as C

DL = os.environ.get("SR_DL", "/hy-tmp/dl")
SETTINGS = {"cdformer_iso": "cdformer_x4_iso.pt", "cdformer_aniso": "cdformer_x4_aniso.pt"}


def load(name):
    sys.path.insert(0, os.path.join(DL, "cdformer"))
    from model.cdformer import CDFormer
    net = CDFormer(types.SimpleNamespace(scale=[4]))
    sd = torch.load(os.path.join(DL, "cdformer", SETTINGS[name]), map_location="cpu", weights_only=True)
    # the released files hold no weights of the HR encoder (model.encoder), which the diffusion inference path does not call;
    # everything else must load exactly (checked here instead of strict=True; deviation logged 2026-12-26)
    r = net.load_state_dict(sd, strict=False)
    assert not r.unexpected_keys and all(k.startswith("encoder.") for k in r.missing_keys), (r.unexpected_keys[:5], [k for k in r.missing_keys if not k.startswith("encoder.")][:5])
    net.encoder = None
    net = net.to(C.DEV).eval()
    for p in net.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def fwd(x):
        torch.manual_seed(20261225)
        y = net((x * 255.0, x * 255.0, True))
        return (y / 255.0).clamp(0, 1)
    return fwd


def selftest():
    ch, m0, m, sd0 = FT.setup()
    fit = A.crop8(S.load_set("fit"))[40:50]
    base = float(np.mean(W.sc(m, sd0, fit)))
    for n in SETTINGS:
        f = load(n)
        r = M.evaluate(f, fit, False)
        r2 = M.evaluate(f, fit, False)
        log(n, "clean validation PSNR-Y %.2f (theta0 %.2f) | repeat differs by %.5f | keys %s" % (float(np.mean(r["psnr"])), base, abs(float(np.mean(r["psnr"])) - float(np.mean(r2["psnr"]))), sorted(r)))
        del f
        torch.cuda.empty_cache()
    log("CDF SELFTEST DONE")


def run():
    nets = {n: load(n) for n in SETTINGS}
    _, ds = M.test_sets(None)
    cl = {a: {n: M.evaluate(f, d, n == "BSD100_HR") for n, d in ds.items()} for a, f in nets.items()}
    log("clean sets done")
    for name, desc, fn in MC.CONDITIONS:
        if os.path.exists(os.path.join(M.OUT, f"cdf_{M.slug(name)}.json")):
            continue
        src = A.apply(fn, ds["BSD100_HR"] + ds["Urban100_HR"], "main")
        M.save(f"cdf_{M.slug(name)}.json", dict(cond=name, arms={a: dict(source=M.evaluate(f, src), clean=cl[a]) for a, f in nets.items()}))
        log(name, "cdformer arms written")
    log("CDF DONE")


if __name__ == "__main__":
    {"selftest": selftest, "run": run}[sys.argv[1]]()
