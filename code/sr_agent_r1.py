"""SR project, agent study, first round (protocol_log.md 2026-12-09). Conditions are the pipelines written by Codex
(`sr_agent_conds.py`, a copy of sr_agent/codex_conds/conditions.py). Installer: all 26 sites, 16 fit images, ridge 1e-2.

  python sr_agent_r1.py screen          headroom of every pipeline on select: installer with the true pipeline against none
  python sr_agent_r1.py cases KEY.json  case folders for the agent runs (target images: the first 20 select images)
  python sr_agent_r1.py score SUBDIR    after the audit: every case on the dev images (DIV2K 0881-0900), once
"""
import csv, json, os, shutil, subprocess, sys, zlib
import cv2
import numpy as np
import torch
import sr_common as C
import sr_blur_small as S
import sr_blur_ft as FT
import sr_inst_curve as I

P, OUT = "/hy-tmp/pilot", os.environ.get("SRA_OUT", "/hy-tmp/proj/results/sr_agent/r1")
N, LAY = 16, "all"
log = S.log


def conds():
    import importlib
    K = importlib.import_module(os.environ.get("SRA_CONDS", "sr_agent_conds"))   # SRA_CONDS: added 2026-12-11 for the confirmation round
    return {name: (desc, fn) for name, desc, fn in K.CONDITIONS}


def crop8(data):
    out = []
    for iid, hr, lr in data:
        h, w = hr.shape[0] // 8 * 8, hr.shape[1] // 8 * 8
        out.append((iid, np.ascontiguousarray(hr[:h, :w]), np.ascontiguousarray(lr[:h // 4, :w // 4])))
    return out


def apply(fn, data, s):
    """[(id, HR, LR under the pipeline)]; fn None = clean (the set's bicubic LR). data must be cropped to multiples of 8."""
    if fn is None:
        return list(data)
    out = []
    for iid, hr, _ in data:
        lr = fn(torch.from_numpy(hr).to(C.DEV), zlib.crc32(f"{s}/{iid}".encode()) & 0x7FFFFFFF)
        assert lr.dtype == torch.uint8 and tuple(lr.shape) == (hr.shape[0] // 4, hr.shape[1] // 4, 3), (lr.dtype, lr.shape)
        out.append((iid, hr, lr.cpu().numpy()))
    return out


def install(m, m0, sd0, fit, dfit):
    return I.edit(m, m0, sd0, fit, dfit, N, LAY)


def screen():
    os.makedirs(OUT, exist_ok=True)
    ch, m0, m, sd0 = FT.setup()
    fit, sel = crop8(S.load_set("fit")[:N]), crop8(S.load_set("select"))
    res = {}
    for name, (desc, fn) in conds().items():
        try:
            t0 = FT.sync()
            dfit = apply(fn, fit, "fit")
            syn = FT.sync() - t0
            dsel = apply(fn, sel, "select")
            sd, sec = install(m, m0, sd0, fit, dfit)
            none, ed = float(I.score(m, sd0, dsel).mean()), float(I.score(m, sd, dsel).mean())
            res[name] = dict(desc=desc, none=none, edit_true=ed, headroom=ed - none, synth_seconds_16=syn, edit_seconds=sec)
        except Exception as e:                                   # a pipeline that fails is reported and not used
            res[name] = dict(desc=desc, error=repr(e)[:300])
        log(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[name].items() if k != "desc"}))
        json.dump(res, open(os.path.join(OUT, "screen.json"), "w"), indent=1)
        torch.cuda.empty_cache()
    log("SCREEN DONE")


def cases(keyfile):
    key, K = json.load(open(keyfile)), conds()
    shutil.copy(keyfile, os.path.join(P, "root", os.path.basename(keyfile)))
    sel = crop8(S.load_set("select")[:20])
    for case, cond in key.items():
        d, u = os.path.join(P, "cases", case), "u" + case
        assert not os.path.exists(d), d
        for x in ("target_lr", "work", "submission"):
            os.makedirs(os.path.join(d, x))
        os.makedirs(os.path.join(P, "in", case))
        for j, (iid, hr, lr) in enumerate(apply(None if cond == "clean" else K[cond][1], sel, "pilot")):
            cv2.imwrite(os.path.join(d, "target_lr", f"t{j:02d}.png"), np.ascontiguousarray(lr[:, :, ::-1]))
        if subprocess.run(["id", u], capture_output=True).returncode:
            subprocess.run(["useradd", "-M", "-s", "/usr/sbin/nologin", u], check=True)
        subprocess.run(["chown", "-R", u, d], check=True)
        subprocess.run(["chmod", "-R", "go-rwx", d], check=True)
    print(len(key), "cases ready")


DRIVER = """import sys, numpy as np
sys.path.insert(0, "work")
import resolve as R, _degrade as D
out = [D.degrade(np.ascontiguousarray(h[:h.shape[0] // 8 * 8, :h.shape[1] // 8 * 8])) for h in R.fit_hr()[:16]]
np.savez("work/_deg.npz", *out)
"""


def agent_lr(case, src, fit):
    """LR of the 16 fit images under a delivered degrade.py, computed as the case user. (list or None, note)."""
    d = os.path.join(P, "cases", case)
    if not os.path.exists(src):
        return None, "no degrade.py"
    shutil.copy(src, os.path.join(d, "work", "_degrade.py"))
    open(os.path.join(d, "work", "_driver.py"), "w").write(DRIVER)
    for f in ("_degrade.py", "_driver.py"):
        subprocess.run(["chown", "u" + case, os.path.join(d, "work", f)], check=True)
    try:
        r = subprocess.run(["runuser", "-u", "u" + case, "--", "env", f"HOME={d}", f"PYTHONPATH={P}/shared", "timeout", "900", "python", "work/_driver.py"],
                           cwd=d, capture_output=True, text=True)
    except Exception as e:
        return None, "driver error " + repr(e)[:200]
    if r.returncode:
        return None, "degrade.py failed: " + r.stderr[-300:]
    z = np.load(os.path.join(d, "work", "_deg.npz"))
    lrs = [z[f"arr_{i}"] for i in range(len(fit))]
    if any(l.shape != f[2].shape or l.dtype != np.uint8 for f, l in zip(fit, lrs)):
        return None, "degrade.py returns a wrong shape or type"
    return [(iid, hr, l) for (iid, hr, _), l in zip(fit, lrs)], "ok"


def score(sub):
    """SUBDIR/<case>/{decision.txt, degrade.py} from the tool runs and SUBDIR/<case>_oneshot/degrade.py from the one-message arm."""
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "r1.csv")
    assert not os.path.exists(path), "scored once"
    key, K = json.load(open(os.path.join(P, "root", os.environ.get("SRA_KEY", "key_r1.json")))), conds()
    ch, m0, m, sd0 = FT.setup()
    fit, dev = crop8(S.load_set("fit")[:N]), crop8(S.load_set("dev"))
    rows, info, true = [], {}, {}
    for case, cond in key.items():
        fn = None if cond == "clean" else K[cond][1]
        ddev = apply(fn, dev, "dev")
        nets, J = {"none": sd0}, dict(cond=cond)
        if cond not in true:
            true[cond] = install(m, m0, sd0, fit, apply(fn, fit, "fit"))[0]
        nets["edit_true"] = true[cond]
        J["decision"] = open(os.path.join(sub, case, "decision.txt")).read().strip().lower()
        L = os.path.join(P, "root", "ledger", case + ".txt")
        J["gpu_seconds"] = sum(float(l.split()[0]) for l in open(L)) if os.path.exists(L) else 0.0
        ep = os.path.join(P, "cases", case, "submission", "edited.pt")
        if J["decision"] == "edit" and os.path.exists(ep):
            sd = torch.load(ep, map_location=C.DEV)
            if set(sd) == set(sd0) and all(sd[k].shape == sd0[k].shape and torch.isfinite(sd[k]).all() for k in sd0):
                nets["agent_weights"] = sd
            else:
                J["weights"] = "not usable"
        for arm, src in (("tools", os.path.join(sub, case, "degrade.py")), ("oneshot", os.path.join(sub, case + "_oneshot", "degrade.py"))):
            dfit, J[f"degrade_{arm}"] = agent_lr(case, src, fit)
            if dfit is not None:
                nets[f"inst_{arm}"] = install(m, m0, sd0, fit, dfit)[0]
        # the tool arm's result: its decision, then the installer on its degrade.py (its own weights if it gave no usable degrade.py)
        nets["agent"] = nets.get("inst_tools", nets.get("agent_weights", sd0)) if J["decision"] == "edit" else sd0
        for k, sd in nets.items():
            p = I.score(m, sd, ddev)
            J[k] = float(p.mean())
            rows += [[case, cond, k, iid, v] for (iid, _, _), v in zip(ddev, p)]
        info[case] = J
        log(case, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in J.items()}))
        json.dump(info, open(os.path.join(OUT, "r1.json"), "w"), indent=1)
        torch.cuda.empty_cache()
    I.write(path, ["case", "cond", "method", "image", "psnr_y"], rows)
    log("R1 SCORED")


if __name__ == "__main__":
    a = sys.argv
    dict(screen=screen, cases=lambda: cases(a[2]), score=lambda: score(a[2]))[a[1]]()
