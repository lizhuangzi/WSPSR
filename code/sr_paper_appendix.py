"""Appendix tables of the SR paper as LaTeX, from stored readings and result files (no number typed by hand).
  python sr_paper_appendix.py results/sr_agent KEY.json OUTDIR"""
import json, os, re, sys
import numpy as np
d, keyf, out = sys.argv[1:4]
rd = lambda f: open(os.path.join(d, f), encoding="utf-8").read().split("\n")
P = ["K:aniso", "K:disk", "K:ghost", "H:blur_jpeg", "H:blur_noise", "H:blur_noise_jpeg", "O:adobe_as_srgb", "O:matrix_601_709", "O:s_curve", "O:white_balance"]
N = dict(zip(P, ["Anisotropic", "Disk", "Double image", "Blur+JPEG", "Blur+noise", "Blur+n.+JPEG", "Adobe", "Wrong matrix", "S-curve", "White balance"]))
HEAD = "aniso. & disk & double & +JPEG & +noise & +n.+J. & Adobe & matrix & S-curve & wh.\\ bal."
f = lambda v, n=2: ("$-$%.*f" % (n, -v)) if v < -0.5 * 10 ** -n else "%.*f" % (n, abs(v))
w = lambda name, T: open(os.path.join(out, name), "w", encoding="utf-8", newline="\n").write("\n".join(T) + "\n")
L = rd("main_reading.txt")
def block(title):
    i = next(k for k, l in enumerate(L) if l.startswith(title)); cols = L[i + 1].split(); T = {}
    for l in L[i + 2:i + 12]:
        p = l.split(); T[p[0]] = dict(zip(cols, map(float, p[1:])))
    return T
ARMS = [("none", "Unedited"), ("bsrnet", "BSRNet"), ("realesrnet", "Real-ESRNet"), ("dcls1", "DCLS (iso.)"), ("dcls2", "DCLS (aniso.)"), ("zssr", "Self-sup.\\ fine-tuning"),
        ("cmap_D", "Colour map from $S$"), ("search_D", "Our $S$ + fixed recipe"), ("agent", "\\textbf{Ours}"), ("true_search", "True pipeline + recipe")]
# metrics
for name, title, nd in (("appB_ssim.tex", "SSIM-Y on source", 3), ("appB_lpips.tex", "LPIPS on source", 3), ("appB_al.tex", "gain on aligned", 2), ("appB_share.tex", "share of clean images", 2)):
    B = block(title); T = ["\\begin{tabular}{@{}l cccccccccc@{}}", "\\toprule", "Method & " + HEAD + " \\\\", "\\midrule"]
    for a, lab in ARMS:
        if title.startswith("gain") and a == "none": continue
        T.append(lab + " & " + " & ".join(f(B[p][a], nd) for p in P) + " \\\\")
    w(name, T + ["\\bottomrule", "\\end{tabular}"])
# per session
key = json.load(open(keyf)); fid = {}
for l in rd("diag_reading.txt"):
    m = re.match(r"\s+(\w{4}) fidelity\s+([\d.]+)", l)
    if m: fid[m.group(1)] = float(m.group(2))
mean = lambda a: float(np.mean(a["source"]["psnr"])); pool = lambda a: float(np.mean(sum([v["psnr"] for v in a["clean"].values()], [])))
G = block("source gain, PSNR-Y dB"); T = ["\\begin{tabular}{@{}lc cc cc c@{}}", "\\toprule",
     " & & \\multicolumn{2}{c}{LLM's edit} & \\multicolumn{2}{c}{Its $S$ + fixed recipe} & \\\\", "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
     "Pipeline & Session & gain & clean cost & gain & clean cost & Fidelity of $S$ \\\\", "\\midrule"]
none_clean = None
for p in P:
    cases = sorted(c for c in key if key[c].endswith(p))
    for k, c in enumerate(cases):
        J = json.load(open(os.path.join(d, "main", f"agent_{c}.json")))["arms"]
        Bn = json.load(open(os.path.join(d, "main", "blind_" + p.replace(":", "_") + ".json")))["arms"]["none"]; n0 = mean(Bn); none_clean = pool(Bn)
        T.append("%s & %d & %s & %.2f & %s & %.2f & %.1f \\\\" % (N[p] if k == 0 else "", k + 1, f(mean(J["agent"]) - n0), none_clean - pool(J["agent"]),
                                                              f(mean(J["search_D"]) - n0), none_clean - pool(J["search_D"]), fid[c]))
    T.append("\\addlinespace[2pt]")
w("appA_sessions.tex", T[:-1] + ["\\bottomrule", "\\end{tabular}"]); print(len(T) - 7, "session rows; none clean", round(none_clean, 2))
# equal cost
T = ["\\begin{tabular}{@{}l ccc@{}}", "\\toprule", "Pipeline & LLM's edit & Fixed recipe, scaled & Fixed recipe, full \\\\", "\\midrule"]; E = {}
for l in rd("eq_reading.txt"):
    q = [x.strip() for x in l.split("|")]
    if q[0] in P:
        g = lambda s: re.match(r"(-?[\d.]+) \(([\d.]+)\)", s).groups(); E[q[0]] = [g(q[2]), g(q[3]), g(q[4])]
for p in P: T.append(N[p] + " & " + " & ".join("%s (%s)" % (f(float(a)), b) for a, b in E[p]) + " \\\\")
w("appC_eq.tex", T + ["\\bottomrule", "\\end{tabular}"])
# SRTTA
T = ["\\begin{tabular}{@{}l cccc@{}}", "\\toprule", " & \\multicolumn{2}{c}{20 images} & \\multicolumn{2}{c}{Online} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
     "Pipeline & EDSR & RRDB & EDSR & RRDB \\\\", "\\midrule"]; S = {}
for l in rd("srtta_reading.txt"):
    q = [x.strip() for x in l.split("|")]
    if q[0] in P: S[q[0]] = re.findall(r"(-?[\d.]+) \(\s*([\d.]+)\)", q[2])
for p in P: T.append(N[p] + " & " + " & ".join("%s (%s)" % (f(float(a)), b) for a, b in S[p]) + " \\\\")
w("appD_srtta.tex", T + ["\\bottomrule", "\\end{tabular}"])
# kernel basis
T = ["\\begin{tabular}{@{}l ccc@{}}", "\\toprule", "Pipeline & DCLS kernel (iso.) & DCLS kernel (aniso.) & Our $S$ \\\\", "\\midrule"]
for l in rd("dk_reading.txt"):
    q = [x.strip() for x in l.split("|")]
    if q[0] in P:
        a, b = q[1].split(); T.append("%s & %s & %s & %s \\\\" % (N[q[0]], f(float(a)), f(float(b)), f(float(q[3].split()[0]))))
T = T[:4] + sorted(T[4:], key=lambda r: [N[p] for p in P].index(r.split(" & ")[0]))
w("appD_kernel.tex", T + ["\\bottomrule", "\\end{tabular}"])
print("done")
