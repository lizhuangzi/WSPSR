"""SR project: "the edit is the agent's" (protocol_log.md 2026-12-11). The pipeline is known to the agent; it writes the weights.

  python sr_auth.py cases KEY.json   case folders; KEY: {case: "module:condition"} with module sr_agent_conds or sr_conf_conds
  python sr_auth.py score KEY.json   every case once on dev: none, the agent's weights, the routine with the true pipeline from 16
                                     and from 50 fit images; the same three weights on clean dev input; weights changed
"""
import importlib, json, os, subprocess, sys
import cv2
import numpy as np
import torch
import sr_common as C
import sr_blur_small as S
import sr_blur_ft as FT
import sr_inst_curve as I
import sr_agent_r1 as A

P, OUT = "/hy-tmp/pilot", "/hy-tmp/proj/results/sr_agent/auth"
log = S.log


def fn_of(spec):
    mod, name = spec.split(":", 1)
    return dict((n, f) for n, d, f in importlib.import_module(mod).CONDITIONS)[name]


def cases(keyfile):
    key = json.load(open(keyfile))
    sel = A.crop8(S.load_set("select")[:20])
    for case, spec in key.items():
        d, u = os.path.join(P, "cases", case), "u" + case
        assert not os.path.exists(d), d
        for x in ("target_lr", "work", "submission"):
            os.makedirs(os.path.join(d, x))
        os.makedirs(os.path.join(P, "in", case))
        for j, (iid, hr, lr) in enumerate(A.apply(fn_of(spec), sel, "pilot")):
            cv2.imwrite(os.path.join(d, "target_lr", f"t{j:02d}.png"), np.ascontiguousarray(lr[:, :, ::-1]))
        open(os.path.join(d, "source.txt"), "w").write(spec.replace(":", " ", 1))
        if subprocess.run(["id", u], capture_output=True).returncode:
            subprocess.run(["useradd", "-M", "-s", "/usr/sbin/nologin", u], check=True)
        subprocess.run(["chown", "-R", u, d], check=True)
        subprocess.run(["chmod", "-R", "go-rwx", d], check=True)
    print(len(key), "cases ready")


def changed(sd, sd0):
    n = sum(int((sd[k] != sd0[k]).sum()) for k in sd0)
    return n, sum(v.numel() for v in sd0.values()), [k for k in sd0 if bool((sd[k] != sd0[k]).any())]


def score(keyfile):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "auth.json")
    assert not os.path.exists(path), "scored once"
    key = json.load(open(keyfile))
    ch, m0, m, sd0 = FT.setup()
    allfit, dev = A.crop8(S.load_set("fit")), A.crop8(S.load_set("dev"))
    res = {}
    for case, spec in key.items():
        fn = fn_of(spec)
        ddev = A.apply(fn, dev, "dev")
        J, nets = dict(cond=spec), {"none": sd0}
        for n in (16, 50):
            fit = allfit[:n]
            nets[f"routine{n}"] = I.edit(m, m0, sd0, fit, A.apply(fn, fit, "fit"), n, "all")[0]
        ep = os.path.join(P, "cases", case, "submission", "edited.pt")
        if os.path.exists(ep):
            sd = torch.load(ep, map_location=C.DEV)
            if set(sd) == set(sd0) and all(sd[k].shape == sd0[k].shape and torch.isfinite(sd[k]).all() for k in sd0):
                nets["agent"] = {k: sd[k].to(sd0[k].dtype) for k in sd0}
            else:
                J["weights"] = "not usable"
        else:
            J["weights"] = "missing"
        L = os.path.join(P, "root", "ledger", case + ".txt")
        J["gpu_seconds"] = sum(float(l.split()[0]) for l in open(L)) if os.path.exists(L) else 0.0
        for k, sd in nets.items():
            J[k] = float(I.score(m, sd, ddev).mean())
            J[k + "_clean"] = float(I.score(m, sd, dev).mean())
            if k != "none":
                a, b, names = changed(sd, sd0)
                J[k + "_changed"], J[k + "_tensors"] = a / b, len(names)
                if k == "agent":
                    J["agent_tensor_names"] = names[:80]
        res[case] = J
        log(case, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in J.items() if k != "agent_tensor_names"}))
        json.dump(res, open(path + ".part", "w"), indent=1)
        torch.cuda.empty_cache()
    os.replace(path + ".part", path)
    log("AUTH SCORED")


if __name__ == "__main__":
    dict(cases=cases, score=score)[sys.argv[1]](sys.argv[2])
