"""Round sr_nq, the one reading (written before any session ran): sessions with 1 or 10 target images against the scored
20-image sessions of the same pipeline in the main table, the best blind network and the search with the true pipeline.
Source gain = PSNR-Y over the unedited network on the 200 test images; clean cost = mean over the 328 clean images.
  python code/sr_nimg_tab.py results/sr_agent KEY.json N.json MAINKEY.json"""
import json, os, sys, glob
import numpy as np
d, key, num, mkey = sys.argv[1], json.load(open(sys.argv[2])), json.load(open(sys.argv[3])), json.load(open(sys.argv[4]))
mean = lambda v: float(np.mean(v))
cc = lambda a: float(np.mean(np.concatenate([np.asarray(v["psnr"], float) for _, v in sorted(a["clean"].items())])))
BL = ("bsrnet", "realesrnet", "dcls1", "dcls2", "cdformer_iso", "cdformer_aniso")
for spec in sorted(set(key.values())):
    slug = spec.split(":", 1)[1].replace(":", "_"); arms = {}
    for t in ("blind", "cdf", "base"):
        arms.update(json.load(open(os.path.join(d, "main", f"{t}_{slug}.json")))["arms"])
    n0 = arms["none"]; p0, c0 = mean(n0["source"]["psnr"]), cc(n0)
    row = lambda a: (mean(a["source"]["psnr"]) - p0, c0 - cc(a), mean(a["source"]["lpips"]))
    print(f"\n## {spec}   unedited PSNR-Y {p0:.2f}")
    bb = max(BL, key=lambda a: row(arms[a])[0])
    for a in (bb, "true_search", "zssr"):
        print(f"  {a:22s} gain {row(arms[a])[0]:6.2f}  clean cost {row(arms[a])[1]:5.2f}  LPIPS {row(arms[a])[2]:.3f}")
    g20 = []
    for case in sorted(c for c, s in mkey.items() if s == spec):
        J = json.load(open(os.path.join(d, "main", f"agent_{case}.json")))
        if "agent" in J["arms"]:
            r = row(J["arms"]["agent"]); g20.append(r[0])
            sD = row(J["arms"]["search_D"])[0] if "search_D" in J["arms"] else float("nan")
            print(f"  20 images  {case}        gain {r[0]:6.2f}  clean cost {r[1]:5.2f}  LPIPS {r[2]:.3f}  search_D {sD:6.2f}")
    print(f"  20 images  mean {mean(g20):.2f}, range {min(g20):.2f} to {max(g20):.2f}")
    for case in sorted((c for c, s in key.items() if s == spec), key=lambda c: -int(num[c])):
        p = os.path.join(d, "nimg", f"agent_{case}.json")
        if not os.path.exists(p):
            print(f"  {num[case]:>2} images  {case}        no result file"); continue
        J = json.load(open(p)); fails = {k: v["failed"] for k, v in J["info"].items() if "failed" in v}
        if "agent" in J["arms"]:
            r = row(J["arms"]["agent"]); sD = row(J["arms"]["search_D"])[0] if "search_D" in J["arms"] else float("nan")
            dl = r[0] - mean(g20)
            print(f"  {num[case]:>2} images  {case}        gain {r[0]:6.2f}  clean cost {r[1]:5.2f}  LPIPS {r[2]:.3f}  search_D {sD:6.2f}"
                  f"  | vs 20-image mean {dl:+.2f} ({'inside' if min(g20) - 0.15 <= r[0] <= max(g20) + 0.15 else 'outside'} their range +-0.15)"
                  f" | vs best blind ({bb}) {r[0] - row(arms[bb])[0]:+.2f}")
        if fails: print("     FAILED PARTS:", fails)
