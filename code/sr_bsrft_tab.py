"""Reading of the BSRNet fine-tuning baseline (sr_bsrft.py), by the rules fixed in protocol_log.md 2026-12-25. Written before
the result files were fetched.
  python code/sr_bsrft_tab.py RESULT_DIR KEY.json
Source gain and clean cost as in sr_main_tab.py (against the original network; 200 source images, 328 clean images)."""
import collections, json, os, sys
import numpy as np
import sr_main_tab as T
d, keyfile = sys.argv[1:3]
key = json.load(open(keyfile)); by = collections.defaultdict(list)
for c, spec in sorted(key.items()): by[spec.split(":", 1)[1]].append(c)
M = T.M; rows = {}; chk = []
for name in sorted(by):
    bl = json.load(open(os.path.join(d, f"blind_{T.slug(name)}.json")))["arms"]
    bf = json.load(open(os.path.join(d, f"bsrft_{T.slug(name)}.json")))
    none = bl["none"]; n_c = T.clean(none)
    g = lambda arm: T.src(arm) - T.src(none)
    c = lambda arm: float((n_c - T.clean(arm)).mean())
    R = dict(bsrnet=(g(bl["bsrnet"]), c(bl["bsrnet"])), best_blind=max(g(bl[a]) for a in T.BLIND))
    chk.append(abs(T.src(bf["arms"]["bsr_m"]) - T.src(bl["bsrnet"])))
    for a in ("bsr_self", "bsr_mix"):
        R[a] = (g(bf["arms"][a]), c(bf["arms"][a])) if a in bf["arms"] else None
    ag = [json.load(open(os.path.join(d, f"agent_{x}.json")))["arms"] for x in by[name]]
    R["agent"] = (float(np.mean([g(a["agent"]) if "agent" in a else 0.0 for a in ag])), float(np.mean([c(a["agent"]) if "agent" in a else 0.0 for a in ag])))
    R["info"] = bf["info"]; rows[name] = R
print("loading check: largest |bsr_m - bsrnet| in mean source PSNR-Y over pipelines: %.4f dB (must be < 0.01)" % max(chk))
print("source gain (clean cost), dB; against the original network")
print(f"{'pipeline':20s} {'BSRNet':>14s} {'BSRNet-ft self':>16s} {'BSRNet-ft mix':>16s} {'agent':>14s}  best blind")
f = lambda v: "      failed" if v is None else f"{v[0]:6.2f} ({v[1]:4.2f})"
for n, R in rows.items():
    print(f"{n:20s} {f(R['bsrnet']):>14s} {f(R['bsr_self']):>16s} {f(R['bsr_mix']):>16s} {f(R['agent']):>14s}  {R['best_blind']:6.2f}")
rel = lambda a, b: "above" if a - b > M else "below" if b - a > M else "level"
for a in ("bsr_self", "bsr_mix"):
    ok = {n: R for n, R in rows.items() if R[a] is not None}
    vs_b = collections.Counter(rel(R[a][0], R["bsrnet"][0]) for R in ok.values())
    vs_a = collections.Counter(rel(R["agent"][0], R[a][0]) for R in ok.values())
    vs_a6 = collections.Counter(rel(R["agent"][0], R[a][0]) for n, R in ok.items() if n[0] in "KH")
    print(f"{a}: trained on {len(ok)} of {len(rows)} | against BSRNet: {dict(vs_b)} | agent against it, all: {dict(vs_a)}; groups K and H: {dict(vs_a6)}"
          f" | clean cost range {min(R[a][1] for R in ok.values()):.2f} to {max(R[a][1] for R in ok.values()):.2f}; above the 1.0 limit on {sum(R[a][1] > 1.0 for R in ok.values())}"
          f" | agent's clean cost lower on {sum(R['agent'][1] < R[a][1] for R in ok.values())}")
print("steps:", {n: {a: R['info'][a].get('steps') for a in ('bsr_self', 'bsr_mix')} for n, R in rows.items()})
if len(sys.argv) > 3:   # table for the appendix (added 2026-12-26, after the reading above was fixed; same numbers)
    NAMES = {"K:aniso": "Anisotropic", "K:disk": "Disk", "K:ghost": "Double image", "H:blur_jpeg": "Blur+JPEG", "H:blur_noise": "Blur+noise",
             "H:blur_noise_jpeg": "Blur+n.+JPEG", "O:adobe_as_srgb": "Adobe", "O:matrix_601_709": "Wrong matrix", "O:s_curve": "S-curve", "O:white_balance": "White balance"}
    t = lambda v: ("%.2f" % v).replace("-", "$-$")
    cell = lambda v, b=False: ("\\textbf{%s} (%s)" if b else "%s (%s)") % (t(v[0]), t(v[1]))
    L = ["\\begin{tabular}{@{}l c c c c@{}}", "\\toprule", "Pipeline & BSRNet & BSRNet, fine-tuned (self) & BSRNet, fine-tuned (mixed) & Ours \\\\", "\\midrule"]
    for n in NAMES:
        R = rows[n]; arms = ("bsrnet", "bsr_self", "bsr_mix", "agent"); top = max(R[a][0] for a in arms)
        L.append("%s & %s \\\\" % (NAMES[n], " & ".join(cell(R[a], R[a][0] == top) for a in arms)))
        if n in ("K:ghost", "H:blur_noise_jpeg"): L.append("\\addlinespace[2pt]")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(sys.argv[3], "w", encoding="utf-8").write("\n".join(L) + "\n")
