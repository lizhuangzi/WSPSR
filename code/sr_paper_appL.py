"""Appendix table for group L (written before the second sessions' result files are fetched): per pipeline the PSNR-Y of
the unedited network, then source gain (clean cost) of the best blind network, self-supervised fine-tuning, the fixed
recipe on the true pipeline, each LLM session in order of the keys given, and the mean over sessions.
  python code/sr_paper_appL.py results/sr_agent/lum OUT.tex KEY1.json KEY2.json"""
import json, os, sys
import numpy as np
d, out = sys.argv[1], sys.argv[2]
keys = [json.load(open(k)) for k in sys.argv[3:]]
mean = lambda v: float(np.mean(v))
cc = lambda a: float(np.mean(np.concatenate([np.asarray(v["psnr"], float) for _, v in sorted(a["clean"].items())])))
BL = dict(bsrnet="BSRNet", realesrnet="Real-ESRNet", dcls1="DCLS (iso.)", dcls2="DCLS (aniso.)", cdformer_iso="CDFormer (iso.)", cdformer_aniso="CDFormer (aniso.)")
ROWS = [("L:demosaic", "Demosaicing"), ("L:lateral_ca", "Lateral CA"), ("L:vignette", "Vignetting")]
num = lambda x: (f"{x:.2f}" if x >= 0 else f"$-${-x:.2f}") if abs(x) >= 0.005 else "0.00"
L = ["\\begin{tabular}{@{}l c l c c c c c c@{}}", "\\toprule",
     " & Unedited & \\multicolumn{2}{c}{Best blind network} & Self-sup. & True pipeline & \\multicolumn{3}{c}{Ours (LLM-written $S$, $E$, $C$)} \\\\",
     "\\cmidrule(lr){3-4}\\cmidrule(lr){7-9}",
     "Pipeline & PSNR-Y & network & gain & fine-tuning & + fixed recipe & session 1 & session 2 & mean \\\\", "\\midrule"]
for name, lab in ROWS:
    arms = {}
    for t in ("blind", "cdf", "base"):
        arms.update(json.load(open(os.path.join(d, f"{t}_{name.replace(':', '_')}.json")))["arms"])
    n0 = arms["none"]; p0, c0 = mean(n0["source"]["psnr"]), cc(n0)
    gc = lambda v: (mean(v["source"]["psnr"]) - p0, c0 - cc(v))
    bb = max(BL, key=lambda a: gc(arms[a])[0])
    ses = []
    for k in keys:
        for case, spec in sorted(k.items()):
            if spec.split(":", 1)[1] == name:
                ses.append(gc(json.load(open(os.path.join(d, f"agent_{case}.json")))["arms"]["agent"]))
    assert len(ses) == 2, (name, len(ses))
    m = (mean([s[0] for s in ses]), mean([s[1] for s in ses]))
    cell = lambda g, bold=False: (f"\\textbf{{{num(g[0])}}}" if bold else num(g[0])) + f" ({g[1]:.2f})"
    cand = dict(bb=gc(arms[bb]), z=gc(arms["zssr"]), m=m); top = max(cand, key=lambda a: cand[a][0])
    L.append(" & ".join([lab, f"{p0:.2f}", BL[bb], cell(cand["bb"], top == "bb"), cell(cand["z"], top == "z"),
                         cell(gc(arms["true_search"])), cell(ses[0]), cell(ses[1]), cell(m, top == "m")]) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(out, "w", encoding="utf8", newline="\n").write("\n".join(L) + "\n")
print("\n".join(L))
