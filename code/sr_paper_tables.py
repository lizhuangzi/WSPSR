"""Table 1 of the SR paper as LaTeX, parsed from the stored readings (main_reading.txt, dk_reading.txt,
srtta_reading.txt). No number is typed by hand.   python sr_paper_tables.py results/sr_agent OUT.tex"""
import os, re, sys
d, out = sys.argv[1:3]
rd = lambda f: open(os.path.join(d, f), encoding="utf-8").read().split("\n")
L = rd("main_reading.txt")
def block(title):
    i = next(k for k, l in enumerate(L) if l.startswith(title)); cols = L[i + 1].split(); T = {}
    for l in L[i + 2:i + 12]:
        p = l.split(); T[p[0]] = dict(zip(cols, map(float, p[1:])))
    return T
G, K = block("source gain, PSNR-Y dB"), block("clean cost dB over 328")
P = ["K:aniso", "K:disk", "K:ghost", "H:blur_jpeg", "H:blur_noise", "H:blur_noise_jpeg", "O:adobe_as_srgb", "O:matrix_601_709", "O:s_curve", "O:white_balance"]
kb, kbc, sr, src = {}, {}, {}, {}
for l in rd("dk_reading.txt"):
    p = [x.strip() for x in l.split("|")]
    if p[0] in P:
        m = re.match(r"(-?[\d.]+) \(([\d.]+)\)", p[2]); kb[p[0]], kbc[p[0]] = float(m.group(1)), float(m.group(2))
for l in rd("srtta_reading.txt"):
    p = [x.strip() for x in l.split("|")]
    if p[0] in P:
        arms = [(float(a), float(b)) for a, b in re.findall(r"(-?[\d.]+) \(\s*([\d.]+)\)", p[2])]; assert len(arms) == 4
        sr[p[0]], src[p[0]] = max(arms); assert abs(sr[p[0]] - float(p[3])) < 1e-9
assert len(kb) == 10 and len(sr) == 10
rows = [("none", "Unedited network (PSNR-Y)", {p: G[p]["none"] for p in P}, None),
        ("B", "BSRNet", {p: G[p]["bsrnet"] for p in P}, [K[p]["bsrnet"] for p in P]),
        ("B", "Real-ESRNet", {p: G[p]["realesrnet"] for p in P}, [K[p]["realesrnet"] for p in P]),
        ("B", "DCLS (isotropic)", {p: G[p]["dcls1"] for p in P}, [K[p]["dcls1"] for p in P]),
        ("B", "DCLS (anisotropic)", {p: G[p]["dcls2"] for p in P}, [K[p]["dcls2"] for p in P]),
        ("U", "Self-supervised fine-tuning", {p: G[p]["zssr"] for p in P}, [K[p]["zssr"] for p in P]),
        ("U", "SRTTA (best of four variants)", sr, [src[p] for p in P]),
        ("U", "Input colour map from $S$", {p: G[p]["cmap_D"] for p in P}, [K[p]["cmap_D"] for p in P]),
        ("U", "DCLS kernel + fixed recipe", kb, [kbc[p] for p in P]),
        ("U", "Our $S$ + fixed recipe", {p: G[p]["search_D"] for p in P}, [K[p]["search_D"] for p in P]),
        ("U", "\\textbf{Ours} (LLM-written $S$, $E$, $C$)", {p: G[p]["agent"] for p in P}, [K[p]["agent"] for p in P]),
        ("O", "True pipeline + fixed recipe", {p: G[p]["true_search"] for p in P}, [K[p]["true_search"] for p in P])]
best = {p: max(r[2][p] for r in rows if r[0] in "BU") for p in P}
f = lambda v: ("$-$%.2f" % -v) if v < -0.004 else "%.2f" % abs(v)
T = ["\\begin{tabular}{@{}l ccc ccc cccc c@{}}", "\\toprule",
     " & \\multicolumn{3}{c}{Kernel (K)} & \\multicolumn{3}{c}{Higher-order (H)} & \\multicolumn{4}{c}{Outside both families (O)} & Clean \\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-11}",
     "Method & aniso. & disk & double & +JPEG & +noise & +n.+J. & Adobe & matrix & S-curve & wh.\\ bal. & cost \\\\", "\\midrule"]
head = {"B": "\\emph{No image from the source}", "U": "\\emph{20 unpaired LR images from the source}", "O": "\\emph{Pipeline known (reference)}"}
last = None
for g, name, v, c in rows:
    if g in head and g != last:
        T.append("\\addlinespace[2pt]\\multicolumn{12}{@{}l}{%s} \\\\" % head[g])
    last = g
    cells = [("\\textbf{%s}" % f(v[p])) if g in "BU" and v[p] >= best[p] - 1e-9 else f(v[p]) for p in P]
    cc = "--" if c is None else ("%.2f" % c[0] if max(c) - min(c) < 0.005 else "%.2f--%.2f" % (min(c), max(c)))
    T.append("%s & %s & %s \\\\" % (name, " & ".join(cells), cc))
    if g == "none": T.append("\\midrule")
T += ["\\bottomrule", "\\end{tabular}"]
open(out, "w", encoding="utf-8", newline="\n").write("\n".join(T) + "\n"); print("\n".join(T))
