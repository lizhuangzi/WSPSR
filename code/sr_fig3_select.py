"""Figure 3: which session, blind network and images are exported. Uses only the per-image PSNR already in the result
files; no image is looked at. Rule (fixed in protocol_log.md 2026-12-24 before any output image existed):
 per pipeline: session = the scored with-D session whose mean source gain is closest to the pipeline's session mean;
 blind = the blind network with the highest mean source PSNR-Y; images = ranks 50, 100, 150 of the 200 source images
 sorted ascending by (session PSNR-Y - unedited PSNR-Y), i.e. lower quartile, median, upper quartile of the gain.
  python sr_fig3_select.py KEY.json results/sr_agent/main OUT.json"""
import json, os, sys
import numpy as np
key, main, out = sys.argv[1:4]
key = json.load(open(key)); slug = lambda n: n.replace(":", "_")
spec = []
for cond in sorted(set(key.values())):
    name = cond.split(":", 1)[1]
    B = json.load(open(os.path.join(main, f"blind_{slug(name)}.json")))["arms"]
    none = np.array(B["none"]["source"]["psnr"])
    cases = sorted(c for c in key if key[c] == cond)
    ag = {c: np.array(json.load(open(os.path.join(main, f"agent_{c}.json")))["arms"]["agent"]["source"]["psnr"]) for c in cases}
    g = {c: float((a - none).mean()) for c, a in ag.items()}; mu = float(np.mean(list(g.values())))
    case = min(cases, key=lambda c: (abs(g[c] - mu), c))
    blind = max((n for n in B if n != "none"), key=lambda n: np.mean(B[n]["source"]["psnr"]))
    order = np.argsort(ag[case] - none, kind="stable")
    idx = [int(order[r]) for r in (50, 100, 150)]
    spec.append(dict(cond=name, case=case, blind=blind, idx=idx,
                     psnr={a: [float(x[i]) for i in idx] for a, x in (("none", none), ("blind", np.array(B[blind]["source"]["psnr"])), ("agent", ag[case]))}))
    print(f"{name:22s} session {case} (gain {g[case]:+.2f}, mean {mu:+.2f}) blind {blind:10s} images {idx} gains {[round(float(ag[case][i]-none[i]),2) for i in idx]}")
json.dump(spec, open(out, "w"), indent=1)
