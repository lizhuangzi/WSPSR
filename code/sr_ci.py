"""Paired bootstrap intervals over test images for the main comparison of the SR paper (method: protocol_log 2026-12-25).
  python code/sr_ci.py RESULT_DIR KEY.json OUT_TEX"""
import collections, json, os, sys
import numpy as np
d, keyfile, out = sys.argv[1:4]
BLIND = ("bsrnet", "realesrnet", "dcls1", "dcls2", "cdformer_iso", "cdformer_aniso")   # six since 2026-12-26 (CDFormer added)
NAMES = {"K:aniso": "Anisotropic", "K:disk": "Disk", "K:ghost": "Double image", "H:blur_jpeg": "Blur+JPEG", "H:blur_noise": "Blur+noise",
         "H:blur_noise_jpeg": "Blur+n.+JPEG", "O:adobe_as_srgb": "Adobe", "O:matrix_601_709": "Wrong matrix", "O:s_curve": "S-curve", "O:white_balance": "White balance"}
BN = {"bsrnet": "BSRNet", "realesrnet": "Real-ESRNet", "dcls1": "DCLS (iso.)", "dcls2": "DCLS (aniso.)", "cdformer_iso": "CDFormer (iso.)", "cdformer_aniso": "CDFormer (aniso.)"}
rng = np.random.default_rng(20261225)
def ci(x):
    x = np.asarray(x, float); idx = rng.integers(0, len(x), (10000, len(x))); m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
cl = lambda arm: np.concatenate([np.asarray(v["psnr"], float) for _, v in sorted(arm["clean"].items())])
key = json.load(open(keyfile)); by = collections.defaultdict(list)
for c, s in sorted(key.items()): by[s.split(":", 1)[1]].append(c)
f = lambda t: ("$-$%.2f" % -t[0] if t[0] < -0.004 else "%.2f" % abs(t[0])) + " [" + ", ".join(("$-$%.2f" % -v if v < -0.004 else "%.2f" % abs(v)) for v in t[1:]) + "]"
rows = []
for name in NAMES:
    bl = json.load(open(os.path.join(d, "blind_%s.json" % name.replace(":", "_"))))["arms"]
    bl.update(json.load(open(os.path.join(d, "cdf_%s.json" % name.replace(":", "_"))))["arms"])
    A = [json.load(open(os.path.join(d, "agent_%s.json" % c)))["arms"]["agent"] for c in by[name]]
    a = np.mean([x["source"]["psnr"] for x in A], 0); n = np.asarray(bl["none"]["source"]["psnr"], float); assert len(a) == len(n) == 200
    best = max(BLIND, key=lambda b: np.mean(bl[b]["source"]["psnr"])); b = np.asarray(bl[best]["source"]["psnr"], float)
    cost = cl(bl["none"]) - np.mean([cl(x) for x in A], 0); assert len(cost) == 328
    g, v, c = ci(a - n), ci(a - b), ci(cost)
    print("%-18s n=%d gain %s | vs %-11s %s | cost %s" % (name, len(A), g, best, v, c))
    rows.append("%s & %s & %s & %s & %s \\\\" % (NAMES[name], f(g), BN[best], f(v), f(c)))
    if name in ("K:ghost", "H:blur_noise_jpeg"): rows.append("\\addlinespace[2pt]")
open(out, "w", encoding="utf-8").write("\\begin{tabular}{@{}l c l c c@{}}\n\\toprule\nPipeline & Gain over $\\theta_0$ & Best blind network & Ours $-$ best blind & Clean cost \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
