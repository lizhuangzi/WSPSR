"""Tables 4 and 5 of the SR paper as LaTeX, parsed from stored readings (an*_reading.txt, net2_reading.txt).
  python sr_paper_tables2.py results/sr_agent OUTDIR"""
import os, re, sys
d, out = sys.argv[1:3]
rd = lambda f: open(os.path.join(d, f), encoding="utf-8").read().split("\n")
P = ["K:aniso", "K:disk", "K:ghost", "H:blur_jpeg", "H:blur_noise", "H:blur_noise_jpeg", "O:adobe_as_srgb", "O:matrix_601_709", "O:s_curve", "O:white_balance"]
N = dict(zip(P, ["Anisotropic", "Disk", "Double image", "Blur+JPEG", "Blur+noise", "Blur+n.+JPEG", "Adobe", "Wrong matrix", "S-curve", "White balance"]))
f = lambda v: ("$-$%.2f" % -v) if v < -0.004 else "%.2f" % abs(v)
A = {}
for fn in ("an_reading_round1.txt", "an2_reading.txt", "an3_reading.txt"):
    for l in rd(fn):
        p = [x.strip() for x in l.split("|")]
        if p[0] in P:
            g, c = re.match(r"\w+\s+(-?[\d.]+) \(([\d.]+)\)", p[1]).groups()
            A[p[0]] = (float(g), float(c), [float(x) for x in re.findall(r"(-?[\d.]+) \(", p[2])], float(p[3].split()[0]), float(p[4]))
assert len(A) == 10
T = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "Pipeline & No forward & With forward & Diff. & Self-s. \\\\", "\\midrule"]
for k, p in enumerate(P):
    g, c, w, z, diff = A[p]
    if k in (3, 6): T.append("\\addlinespace[2pt]")
    T.append("%s & %s (%.2f) & %s & %s & %s \\\\" % (N[p], f(g), c, ", ".join(f(x) for x in w), ("$+$%.2f" % diff) if diff > 0 else f(diff), f(z)))
T += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(out, "tab4.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(T) + "\n"); print("\n".join(T))
B = {}
for l in rd("net2_reading.txt"):
    p = [x.strip() for x in l.split("|")]
    if p[0] and p[0].split()[0] in P and len(p) >= 4:
        B[p[0].split()[0]] = ([float(x) for x in p[2].split()], [float(x) for x in p[3].split()])
assert len(B) == 10
T = ["\\begin{tabular}{@{}l ccc cccc@{}}", "\\toprule", " & \\multicolumn{3}{c}{RRDB} & \\multicolumn{4}{c}{SwinIR-M} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(l){5-8}",
     "Pipeline & $S$ & true & gap & $S$ & true & gap & cost \\\\", "\\midrule"]
for k, p in enumerate(P):
    a, b = B[p]
    if k in (3, 6): T.append("\\addlinespace[2pt]")
    T.append("%s & %s & %s \\\\" % (N[p], " & ".join(f(x) for x in a), " & ".join(f(x) for x in b[:4])))
T += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(out, "tab5.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(T) + "\n"); print("\n".join(T))
