"""SR Table 3 material (protocol_log.md 2026-12-24): LR fidelity of each scored session's degrade.py to the true pipeline.
  python -I code/sr_diag_tab.py B100_HR_DIR KEY_MQ26.json RESULT_DIR
Fidelity = mean RGB PSNR (uint8, 4-pixel border removed) to the true pipeline's LR (seed 0) over the HR images.
Written before it is run; run once. Output results/sr_agent/diag_reading.txt."""
import collections, glob, importlib.util, json, os, sys
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sr_main_conds as MC


def load(p):
    s = importlib.util.spec_from_file_location("d_" + os.path.basename(os.path.dirname(p)), p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m.degrade


def psnr(a, b):
    a, b = a[4:-4, 4:-4].astype(float), b[4:-4, 4:-4].astype(float)
    return 10 * np.log10(255 ** 2 / max(((a - b) ** 2).mean(), 1e-9))


def bicubic(h):
    x = torch.from_numpy(h).permute(2, 0, 1)[None].float()
    y = F.interpolate(x, scale_factor=0.25, mode="bicubic", antialias=True, align_corners=False)
    return y[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()


def spearman(a, b):
    r = lambda v: np.argsort(np.argsort(v)).astype(float)
    return float(np.corrcoef(r(np.asarray(a)), r(np.asarray(b)))[0, 1])


def main(hrdir, keyfile, resdir):
    fs = sorted(glob.glob(os.path.join(hrdir, "*.png")))
    assert len(fs) == 100, len(fs)
    imgs = []
    for f in fs:
        a = np.asarray(Image.open(f).convert("RGB"))
        imgs.append(np.ascontiguousarray(a[:a.shape[0] // 8 * 8, :a.shape[1] // 8 * 8]))
    conds, P = MC.build()
    true = {n: f for n, d, f in conds}
    run = lambda f, seed=0: (lambda h: np.asarray(f(torch.from_numpy(h), seed).cpu()))
    kern = {"H:blur_jpeg": MC.k_aniso(P["H1"]["sigma"], P["H1"]["sigma"], 0),
            "H:blur_noise": MC.k_aniso(P["H2"]["sigma"], P["H2"]["sigma"], 0),
            "H:blur_noise_jpeg": MC.k_aniso(P["H3"]["s1"], P["H3"]["s2"], P["H3"]["deg"]),
            "O:adobe_as_srgb": MC.k_aniso(P["O1"]["sigma"], P["O1"]["sigma"], 0),
            "O:matrix_601_709": MC.k_aniso(P["O2"]["s1"], P["O2"]["s2"], P["O2"]["deg"]),
            "O:white_balance": MC.k_disk(P["O3"]["radius"]),
            "O:s_curve": MC.k_aniso(P["O4"]["sigma"], P["O4"]["sigma"], 0)}
    key = json.load(open(keyfile))
    by = collections.defaultdict(list)
    for c, s in key.items():
        by[s.split(":", 1)[1]].append(c)
    assert sum(map(len, by.values())) == 26
    out = ["LR fidelity of each session's degradation program to the true pipeline: mean RGB PSNR (dB) on 100 B100 images.",
           "gain = the session's source gain PSNR-Y (dB) from agent_<case>.json."]
    rows, n = [], collections.Counter()
    for p in sorted(by):
        t = run(true[p])
        T = [t(h) for h in imgs]
        fid = lambda fn: float(np.mean([psnr(fn(h), y) for h, y in zip(imgs, T)]))
        fb = fid(bicubic)
        ref = [f"bicubic {fb:.2f}"]
        fk = None
        if p in kern:
            fk = fid(run(MC.pipe(kern[p])))
            ref.append(f"true kernel only {fk:.2f}")
        if "noise" in p:
            ref.append(f"true pipeline, other seed {fid(run(true[p], 7)):.2f}")
        out.append(f"{p}: " + "; ".join(ref))
        none = json.load(open(os.path.join(resdir, f"blind_{p.replace(':', '_')}.json")))["arms"]["none"]
        n0 = float(np.mean(none["source"]["psnr"]))
        sess = []
        for c in sorted(by[p]):
            try:
                f = fid(load(f"editor/sr_mq/case_{c}/degrade.py"))
            except Exception as e:
                out.append(f"   {c} FAILED {repr(e)[:120]}")
                n["failed"] += 1
                continue
            g = float(np.mean(json.load(open(os.path.join(resdir, f"agent_{c}.json")))["arms"]["agent"]["source"]["psnr"])) - n0
            out.append(f"   {c} fidelity {f:6.2f}  (minus bicubic {f - fb:+6.2f}" + (f", minus true kernel only {f - fk:+6.2f}" if fk is not None else "") + f")  gain {g:5.2f}")
            rows.append((f - fb, g))
            sess.append((f, g))
            n["above"] += f > fb
            if p in ("K:aniso", "K:disk"):
                n["k45"] += f >= 45
                n["k"] += 1
            if p == "O:white_balance":
                n["wb_below"] += f < fk
        if len(sess) >= 2:
            best = max(sess)[1]
            n["agree"] += best >= max(g for _, g in sess) - 0.15
            n["pipes"] += 1
    rho = spearman([r[0] for r in rows], [r[1] for r in rows])
    out += ["",
            f"above plain bicubic: {n['above']} of {len(rows)} sessions (expected >= 23 of 26, 80%); failed to run: {n['failed']}",
            f"K:aniso and K:disk sessions with fidelity >= 45 dB: {n['k45']} of {n['k']} (expected all, 60%)",
            f"white-balance programs below the true-kernel-only reference: {n['wb_below']} of 2 (expected both, 70%)",
            f"Spearman (fidelity minus bicubic, source gain) over {len(rows)} sessions: {rho:+.2f} (expected > 0, 80%; > 0.5, 45%)",
            f"highest-fidelity session has the highest gain (within 0.15 dB) in {n['agree']} of {n['pipes']} pipelines (expected >= 6 of 10, 40%)"]
    t = "\n".join(out)
    open(os.path.join(os.path.dirname(resdir.rstrip("/\\")), "diag_reading.txt"), "w", encoding="utf-8").write(t + "\n")
    print(t)


if __name__ == "__main__":
    main(*sys.argv[1:4])
