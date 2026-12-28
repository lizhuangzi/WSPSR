"""CDFormer rows for the SR paper's tables, from the stored result files (no number typed by hand). Written 2026-12-26 after
the reading by sr_cdformer_tab.py; same definitions as sr_main_tab.py.
  python code/sr_cdf_paper.py RESULT_DIR KEY.json PAPER_DIR      inserts rows into app/appB_{ssim,lpips,al,share}.tex (idempotent)"""
import collections, json, os, sys
import numpy as np
import sr_main_tab as T
d, keyfile, paper = sys.argv[1:4]
P = ["K:aniso", "K:disk", "K:ghost", "H:blur_jpeg", "H:blur_noise", "H:blur_noise_jpeg", "O:adobe_as_srgb", "O:matrix_601_709", "O:s_curve", "O:white_balance"]
CDF = (("cdformer_iso", "CDFormer (iso.)", "CDFormer (isotropic)"), ("cdformer_aniso", "CDFormer (aniso.)", "CDFormer (anisotropic)"))
f = lambda v, n=2: ("$-$%.*f" % (n, -v)) if v < -0.5 * 10 ** -n else "%.*f" % (n, abs(v))
key = json.load(open(keyfile)); by = collections.defaultdict(list)
for c, s in sorted(key.items()): by[s.split(":", 1)[1]].append(c)
R = {a: collections.defaultdict(list) for a, _, _ in CDF}; al = {}
for p in P:
    bl = json.load(open(os.path.join(d, f"blind_{T.slug(p)}.json")))["arms"]; cf = json.load(open(os.path.join(d, f"cdf_{T.slug(p)}.json")))["arms"]
    none = bl["none"]; nc = T.clean(none)
    for a, _, _ in CDF:
        c = nc - T.clean(cf[a]); r = R[a]
        r["gain"].append(T.src(cf[a]) - T.src(none)); r["al"].append(T.src(cf[a], "psnr_al") - T.src(none, "psnr_al"))
        r["ssim"].append(T.src(cf[a], "ssim")); r["lpips"].append(T.src(cf[a], "lpips")); r["cost"].append(float(c.mean())); r["share"].append(float((c > 3).mean()))
    g_al = lambda arm: T.src(arm, "psnr_al") - T.src(none, "psnr_al")
    ag = float(np.mean([g_al(json.load(open(os.path.join(d, f"agent_{x}.json")))["arms"]["agent"]) for x in by[p]]))
    al[p] = (ag, max(g_al(bl[b]) for b in T.BLIND), max([g_al(bl[b]) for b in T.BLIND] + [g_al(cf[a]) for a, _, _ in CDF]))
print("Table 1 rows:")
for a, _, lab in CDF: print(lab + " & " + " & ".join(f(v) for v in R[a]["gain"]) + " & %.2f \\\\" % R[a]["cost"][0])
print("gain after colour alignment: agent | best of four | best of six")
for p in P: print("  %-20s %6.2f %6.2f %6.2f" % ((p,) + al[p]))
rel = lambda x, y: "above" if x - y > 0.15 else "below" if y - x > 0.15 else "level"
print("  group O after alignment, agent against best of six:", dict(collections.Counter(rel(al[p][0], al[p][2]) for p in P if p[0] == "O")))
for name, k, nd in (("appB_ssim.tex", "ssim", 3), ("appB_lpips.tex", "lpips", 3), ("appB_al.tex", "al", 2), ("appB_share.tex", "share", 2)):
    fn = os.path.join(paper, "app", name); L = [l for l in open(fn, encoding="utf-8").read().split("\n") if not l.startswith("CDFormer")]
    i = next(j for j, l in enumerate(L) if l.startswith("DCLS (aniso.)"))
    L[i + 1:i + 1] = [lab + " & " + " & ".join(f(v, nd) for v in R[a][k]) + " \\\\" for a, lab, _ in CDF]
    open(fn, "w", encoding="utf-8", newline="\n").write("\n".join(L))
print("appendix tables updated")
