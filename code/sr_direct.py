"""SR project, "edit without a model of the pipeline" (protocol_log.md 2026-12-15).

No kernel is estimated and no degraded image is made from a high-resolution image. The weights are changed from the
statistics of two UNPAIRED sets: the 20 target LR images and bicubic LR of generic images (other scenes).

  arms    coral   at 25 sites (first conv, conv5 of RDB3 of every block, trunk conv) the conv's OUTPUT channels on the
                  targets are mapped onto mean and covariance of the original network's output on bicubic input
                  (Gaussian optimal-transport map, 64 x 64, written into the conv: W' = A W).
          ot_in   the first conv only: the map is on the conv's INPUT patches (3 x 3 x 3 = 27 values): W' = W A.
          ot_ac   the first conv only, input patches, but only the part that is zero-mean per colour channel is
                  mapped (added after the first self-test; colour and brightness are left alone).
          ot_all  the same input-patch map at all 25 sites, one after another, the targets going through the edited
                  network and the bicubic images through the original one.
  python sr_direct.py selftest   development kernels (motion_11_135, Gaussian 1.8) and clean targets; ridge EPS grid;
                                 scored on fit images 40..49. No test condition is touched.
  python sr_direct.py script EPS once: per condition of sr_kmix_conds plus a clean control, dev PSNR-Y of the three arms.
  python sr_direct.py agent KEY  once: the agents' own weights (cases/<case>/submission/edited.pt) on their condition.
"""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
import sr_common as C
import sr_blur_small as S
import sr_blur_ft as FT
import sr_agent_r1 as A
import sr_inst_curve as I
import sr_auth as AU
import sr_kmix_conds as KC

OUT, P = "/hy-tmp/proj/results/sr_agent/direct", "/hy-tmp/pilot"
log = S.log
torch.set_grad_enabled(False)
PER = 5000        # positions per chunk: 20 images x 4 chunks x 5000 = 400k patches per set and site


class Stat:
    def __init__(self):
        self.S = self.s = None
        self.n = 0

    def add(self, Z):
        if len(Z) > PER:                                # a fixed number of positions per chunk, spread evenly
            Z = Z[torch.linspace(0, len(Z) - 1, PER, device=Z.device).long()]
        if self.S is None:
            self.S, self.s = torch.zeros(Z.shape[1], Z.shape[1], dtype=torch.float64, device=Z.device), torch.zeros(Z.shape[1], dtype=torch.float64, device=Z.device)
        self.S += (Z.T @ Z).double()                    # single precision per chunk, double in the sum
        self.s += Z.double().sum(0)
        self.n += len(Z)

    def patches(self, z):
        zp, H = F.pad(z, (1, 1, 1, 1)), z.shape[2]
        step = max(1, H // 4 + 1)                       # four chunks per image
        for r0 in range(0, H, step):
            self.add(F.unfold(zp[:, :, r0:min(H, r0 + step) + 2], 3)[0].T)

    def channels(self, o):
        self.add(o[0].reshape(o.shape[1], -1).T)

    def get(self):
        mu = self.s / self.n
        return mu, self.S / self.n - torch.outer(mu, mu)


def _sqrt(M, inv=False):
    w, V = torch.linalg.eigh((M + M.T) / 2)
    w = w.clamp_min(1e-12 * float(w.max()))
    return (V * (w.rsqrt() if inv else w.sqrt())) @ V.T


def ot_map(st, sc, eps):
    """Gaussian optimal-transport map from the target statistics st onto the clean ones sc: x -> A (x - mt) + mc."""
    (mt, Ct), (mc, Cc) = st.get(), sc.get()
    reg = eps * float(Cc.diagonal().mean()) * torch.eye(len(Cc), dtype=torch.float64, device=Cc.device)
    Ct, Cc = Ct + reg, Cc + reg
    h, hi = _sqrt(Ct), _sqrt(Ct, inv=True)
    return hi @ _sqrt(h @ Cc @ h) @ hi, mt, mc


def fold_in(conv, st, sc, eps):
    A_, mt, mc = ot_map(st, sc, eps)
    W = conv.weight.data.reshape(conv.out_channels, -1).double()
    conv.bias.data += (W @ (mc - A_ @ mt)).float()
    conv.weight.data = (W @ A_).reshape(conv.weight.shape).float()


def fold_ac(conv, st, sc, eps):
    """First conv only: the map acts on the part of the 3 x 3 patch that is zero-mean per colour channel (24 of 27
    dimensions); the patch mean per channel (colour, brightness) and the bias are left as they are."""
    (_, Ct), (_, Cc) = st.get(), sc.get()
    n = len(Ct)
    Pm = torch.kron(torch.eye(n // 9, dtype=torch.float64, device=Ct.device), torch.full((9, 9), 1 / 9.0, dtype=torch.float64, device=Ct.device))
    w, V = torch.linalg.eigh(torch.eye(n, dtype=torch.float64, device=Ct.device) - Pm)
    Q = V[:, w > 0.5]
    a, b = Q.T @ Ct @ Q, Q.T @ Cc @ Q
    reg = eps * float(b.diagonal().mean()) * torch.eye(len(b), dtype=torch.float64, device=b.device)
    a, b = a + reg, b + reg
    h, hi = _sqrt(a), _sqrt(a, inv=True)
    A_ = Pm + Q @ (hi @ _sqrt(h @ b @ h) @ hi) @ Q.T
    W = conv.weight.data.reshape(conv.out_channels, -1).double()
    conv.weight.data = (W @ A_).reshape(conv.weight.shape).float()


def fold_out(conv, st, sc, eps):
    A_, mt, mc = ot_map(st, sc, eps)
    W = conv.weight.data.reshape(conv.out_channels, -1).double()
    conv.bias.data = (A_ @ (conv.bias.data.double() - mt) + mc).float()
    conv.weight.data = (A_ @ W).reshape(conv.weight.shape).float()


def _site(conv, conv0, run, run0, xt, xc, kind, eps):
    """One site. run(x)/run0(x) are forward calls that pass through conv / conv0."""
    st, sc, box = Stat(), Stat(), {}
    for cv, fn, xs, s in ((conv, run, xt, st), (conv0, run0, xc, sc)):
        hook = cv.register_forward_hook(lambda mod, inp, out: box.update(z=inp[0], o=out))
        for x in xs:
            fn(x)
            s.patches(box["z"]) if kind in ("in", "ac") else s.channels(box["o"])
        hook.remove()
    dict(**{"in": fold_in}, out=fold_out, ac=fold_ac)[kind](conv, st, sc, eps)


def direct(m, m0, sd0, tlr, clr, arm, eps):
    """State dict of one arm. tlr: target LR images (uint8); clr: bicubic LR of other scenes (uint8). Unpaired."""
    m.load_state_dict(sd0)
    xt, xc = [C.t(a)[None] for a in tlr], [C.t(a)[None] for a in clr]
    kind = dict(coral="out", ot_ac="ac").get(arm, "in")
    _site(m.model[0], m0.model[0], m.model[0], m0.model[0], xt, xc, kind, eps)
    if arm not in ("ot_in", "ot_ac"):
        sub, sub0 = m.model[1].sub, m0.model[1].sub
        ft, fc = [m.model[0](x) for x in xt], [m0.model[0](x) for x in xc]
        ct, cc = list(ft), list(fc)
        for i in range(23):
            _site(sub[i].RDB3.conv5[0], sub0[i].RDB3.conv5[0], sub[i], sub0[i], ct, cc, kind, eps)
            ct, cc = [sub[i](z) for z in ct], [sub0[i](z) for z in cc]
        _site(sub[23], sub0[23], sub[23], sub0[23], ct, cc, kind, eps)
    sd = I.clone(m)
    assert all(torch.isfinite(v).all() for v in sd.values())
    torch.cuda.empty_cache()
    return sd


ARMS = ("coral", "ot_in", "ot_all", "ot_ac")


def selftest2():
    """After selftest lost 5 dB on clean targets: (a) the clean set against itself must change nothing (a check of the
    code); (b) ot_ac, which leaves colour and brightness alone, on the same three development cases."""
    ch, m0, m, sd0 = FT.setup()
    allfit, sel = A.crop8(S.load_set("fit")), A.crop8(S.load_set("select")[:20])
    clr, held = [lr for _, _, lr in allfit[:20]], allfit[40:50]
    for arm in ARMS:
        sd = direct(m, m0, sd0, clr, clr, arm, 1e-2)
        log("same set twice", arm, "max |dw| %.2e" % max(float((sd[k] - sd0[k]).abs().max()) for k in sd0), "held clean %.2f" % float(I.score(m, sd, held).mean()))
    for name, k in (("motion_11_135", KC.k_motion(11, 135)), ("gauss_1.8", KC.k_aniso(1.8, 1.8, 0)), ("clean", None)):
        fn = None if k is None else KC.CC._plain(KC.kbase(k))
        tlr, dh = [lr for _, _, lr in A.apply(fn, sel, "pilot")], A.apply(fn, held, "fit")
        row = {"none": round(float(I.score(m, sd0, dh).mean()), 2)}
        for eps in (1e-1, 1e-2, 1e-3):
            row[f"ot_ac@{eps:g}"] = round(float(I.score(m, direct(m, m0, sd0, tlr, clr, "ot_ac", eps), dh).mean()), 2)
        log(name, json.dumps(row))


def selftest():
    ch, m0, m, sd0 = FT.setup()
    allfit, sel = A.crop8(S.load_set("fit")), A.crop8(S.load_set("select")[:20])
    clr, held = [lr for _, _, lr in allfit[:20]], allfit[40:50]
    m.load_state_dict(sd0)
    for name, k in (("motion_11_135", KC.k_motion(11, 135)), ("gauss_1.8", KC.k_aniso(1.8, 1.8, 0)), ("clean", None)):
        fn = None if k is None else KC.CC._plain(KC.kbase(k))
        tlr, dh = [lr for _, _, lr in A.apply(fn, sel, "pilot")], A.apply(fn, held, "fit")
        row = {"none": round(float(I.score(m, sd0, dh).mean()), 2)}
        for arm in ARMS:
            for eps in (1e-1, 1e-2, 1e-3):
                sd = direct(m, m0, sd0, tlr, clr, arm, eps)
                row[f"{arm}@{eps:g}"] = round(float(I.score(m, sd, dh).mean()), 2)
        log(name, json.dumps(row))


def script(eps):
    eps = float(eps)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "script.json")
    assert not os.path.exists(path), "once"
    ch, m0, m, sd0 = FT.setup()
    allfit, dev, sel = A.crop8(S.load_set("fit")), A.crop8(S.load_set("dev")), A.crop8(S.load_set("select")[:20])
    clr, res = [lr for _, _, lr in allfit[:20]], {}
    for name, desc, fn in list(KC.CONDITIONS) + [("clean", "", None)]:
        ddev = A.apply(fn, dev, "dev")
        tlr = [lr for _, _, lr in A.apply(fn, sel, "pilot")]
        J = dict(eps=eps, none=float(I.score(m, sd0, ddev).mean()), none_clean=float(I.score(m, sd0, dev).mean()))
        for arm in ARMS:
            sd = direct(m, m0, sd0, tlr, clr, arm, eps)
            a, b, names = AU.changed(sd, sd0)
            J[arm], J[arm + "_clean"], J[arm + "_changed"] = float(I.score(m, sd, ddev).mean()), float(I.score(m, sd, dev).mean()), a / b
        res[name] = J
        log(name, json.dumps({k: round(v, 4) for k, v in J.items()}))
    json.dump(res, open(path, "w"), indent=1)
    log("DIRECT SCRIPT DONE")


def agent(keyfile):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "agent.json")
    assert not os.path.exists(path), "once"
    key = json.load(open(keyfile))
    ch, m0, m, sd0 = FT.setup()
    dev, res = A.crop8(S.load_set("dev")), {}
    for case, spec in key.items():
        fn = None if spec == "clean" else AU.fn_of(spec)
        ddev = A.apply(fn, dev, "dev")
        J = dict(cond=spec, none=float(I.score(m, sd0, ddev).mean()), none_clean=float(I.score(m, sd0, dev).mean()))
        ep, sd = os.path.join(P, "cases", case, "submission", "edited.pt"), None
        if os.path.exists(ep):
            raw = torch.load(ep, map_location=C.DEV, weights_only=True)
            if set(raw) == set(sd0) and all(raw[k].shape == sd0[k].shape and torch.isfinite(raw[k]).all() for k in sd0):
                sd = {k: raw[k].to(sd0[k].dtype) for k in sd0}
        J["weights"] = "ok" if sd is not None else ("not usable" if os.path.exists(ep) else "missing")
        sd = sd if sd is not None else sd0
        a, b, names = AU.changed(sd, sd0)
        J["agent"], J["agent_clean"], J["agent_changed"], J["agent_tensors"] = float(I.score(m, sd, ddev).mean()), float(I.score(m, sd, dev).mean()), a / b, len(names)
        L = os.path.join(P, "root", "ledger", case + ".txt")
        J["gpu_seconds"] = sum(float(l.split()[0]) for l in open(L)) if os.path.exists(L) else 0.0
        res[case] = J
        log(case, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in J.items()}))
    json.dump(res, open(path, "w"), indent=1)
    log("DIRECT AGENT SCORED")


if __name__ == "__main__":
    dict(selftest=selftest, selftest2=selftest2, script=script, agent=agent)[sys.argv[1]](*sys.argv[2:])
