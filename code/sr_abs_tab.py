"""Absolute PSNR-Y on the source images for the appendix of the SR paper (added 2026-12-26; the main table gives gains).
Same files, arms and session averaging as sr_main_tab.py; no number typed by hand.
  python code/sr_abs_tab.py RESULT_DIR KEY.json OUT_TEX"""
import collections, json, os, sys
import numpy as np
import sr_main_tab as T
d, keyfile, out = sys.argv[1:4]
P = ["K:aniso", "K:disk", "K:ghost", "H:blur_jpeg", "H:blur_noise", "H:blur_noise_jpeg", "O:adobe_as_srgb", "O:matrix_601_709", "O:s_curve", "O:white_balance"]
ARMS = [("none", "Unedited"), ("bsrnet", "BSRNet"), ("realesrnet", "Real-ESRNet"), ("dcls1", "DCLS (iso.)"), ("dcls2", "DCLS (aniso.)"), ("cdformer_iso", "CDFormer (iso.)"),
        ("cdformer_aniso", "CDFormer (aniso.)"), ("zssr", "Self-sup.\\ fine-tuning"), ("cmap_D", "Colour map from $S$"), ("search_D", "Our $S$ + fixed recipe"),
        ("agent", "\\textbf{Ours}"), ("true_search", "True pipeline + recipe")]
key = json.load(open(keyfile)); by = collections.defaultdict(list)
for c, s in sorted(key.items()): by[s.split(":", 1)[1]].append(c)
V = collections.defaultdict(dict)
for p in P:
    R = {}
    for f in ("blind", "base", "cdf"): R.update(json.load(open(os.path.join(d, "%s_%s.json" % (f, T.slug(p)))))["arms"])
    for a, _ in ARMS:
        if a in ("agent", "search_D", "cmap_D"):
            J = [json.load(open(os.path.join(d, "agent_%s.json" % c)))["arms"] for c in by[p]]
            assert all(a in j for j in J), (p, a)
            V[a][p] = float(np.mean([T.src(j[a]) for j in J]))
        else:
            V[a][p] = T.src(R[a])
L = ["\\begin{tabular}{@{}l cccccccccc@{}}", "\\toprule", "Method & aniso. & disk & double & +JPEG & +noise & +n.+J. & Adobe & matrix & S-curve & wh.\\ bal. \\\\", "\\midrule"]
for a, lab in ARMS: L.append(lab + " & " + " & ".join("%.2f" % V[a][p] for p in P) + " \\\\")
open(out, "w", encoding="utf-8", newline="\n").write("\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n")
for a, _ in ARMS: print("%-15s" % a, " ".join("%6.2f" % V[a][p] for p in P), "| gain", " ".join("%5.2f" % (V[a][p] - V["none"][p]) for p in P))
