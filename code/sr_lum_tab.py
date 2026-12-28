"""Round sr_lq, the one reading (written before any result file is fetched): per pipeline of group L the source gain
(PSNR-Y over the unedited network, 200 images), the aligned gain, and the clean cost (mean over the 328 clean images, as in the main table), for the
six blind networks, true_search, zssr, cmap_true and the session's arms; then the rule with margin 0.15 dB.
  python sr_lum_tab.py results/sr_agent/lum KEY.json [KEY2.json ...]"""
import json, os, sys, glob
import numpy as np
d = sys.argv[1]; key = {}
for k in sys.argv[2:]: key.update(json.load(open(k)))
slug = lambda n: n.replace(":", "_")
mean = lambda v: float(np.mean(v))
def cc(a): return float(np.mean(np.concatenate([np.asarray(v["psnr"], float) for _, v in sorted(a["clean"].items())])))  # as sr_main_tab.clean: all 328 images
BL = ("bsrnet", "realesrnet", "dcls1", "dcls2", "cdformer_iso", "cdformer_aniso")
for case, spec in sorted(key.items(), key=lambda x: x[1]):
    name = spec.split(":", 1)[1]; arms = {}
    for t in ("blind", "cdf", "base"):
        p = os.path.join(d, f"{t}_{slug(name)}.json")
        if os.path.exists(p): arms.update(json.load(open(p))["arms"])
    p = os.path.join(d, f"agent_{case}.json"); info = {}
    if os.path.exists(p):
        J = json.load(open(p)); arms.update(J["arms"]); info = J["info"]
    n0 = arms["none"]; print(f"\n## {name}  case {case}   unedited: PSNR-Y {mean(n0['source']['psnr']):.2f}, clean {cc(n0):.2f}")
    g = {}
    for a, v in arms.items():
        if a == "none": continue
        g[a] = mean(v["source"]["psnr"]) - mean(n0["source"]["psnr"])
        al = mean(v["source"]["psnr_al"]) - mean(n0["source"]["psnr_al"])
        print(f"  {a:16s} gain {g[a]:6.2f}  aligned {al:6.2f}  clean cost {cc(n0) - cc(v):5.2f}  LPIPS {mean(v['source']['lpips']):.3f}")
    fails = {k: v["failed"] for k, v in info.items() if "failed" in v}
    if fails: print("  FAILED PARTS:", fails)
    bb = max((a for a in BL if a in g), key=lambda a: g[a], default=None)
    if "agent" in g and bb:
        dlt = g["agent"] - g[bb]
        print(f"  agent vs best blind ({bb} {g[bb]:.2f}): {dlt:+.2f} -> {'above' if dlt > 0.15 else 'below' if dlt < -0.15 else 'level'}"
              + (f" | vs true_search {g['agent'] - g['true_search']:+.2f}" if "true_search" in g else "") + (f" | vs search_D {g['agent'] - g['search_D']:+.2f}" if "search_D" in g else ""))
