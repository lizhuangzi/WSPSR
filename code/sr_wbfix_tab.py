"""Reading of the white-balance test (written before the result files are fetched).
  python sr_wbfix_tab.py results/sr_agent/wbfix results/sr_agent/main > results/sr_agent/wbfix_reading.txt"""
import json, os, sys
import numpy as np
new, old = sys.argv[1:3]
mean = lambda a, k="psnr": float(np.mean(a["source"][k]))
def clean(a): return float(np.mean(sum([v["psnr"] for v in a["clean"].values()], [])))  # pooled over the 328 clean images, as the main table
TRUE = 0.37  # true_search source gain on O:white_balance, main_reading.txt
g_new = {}
for c in ("1b64", "24e1"):
    N = json.load(open(os.path.join(new, f"wbfix_{c}.json"))); O = json.load(open(os.path.join(old, f"agent_{c}.json")))
    n0, c0 = mean(N["arms"]["none"]), clean(N["arms"]["none"])
    gn, go, ga = mean(N["arms"]["search_D"]) - n0, mean(O["arms"]["search_D"]) - n0, mean(O["arms"]["agent"]) - n0
    cn, co = c0 - clean(N["arms"]["search_D"]), c0 - clean(O["arms"]["search_D"])
    g_new[c] = (gn, go, cn)
    print(f"{c}: none {n0:.2f} | fixed recipe, diagnosis as written: gain {go:+.2f} clean cost {co:.2f} | fixed recipe, tone step removed: gain {gn:+.2f} clean cost {cn:.2f} | session's own edit {ga:+.2f} | true pipeline + recipe {TRUE:+.2f}")
    print("   search info:", json.dumps({k: v for k, v in N["info"]["search_D"].items() if k != "rows"})[:300])
v = list(g_new.values())
print("E1 both above the as-written recipe gain by > 0.15:", all(a - b > 0.15 for a, b, _ in v))
print("E2 both gains > +0.15:", all(a > 0.15 for a, _, _ in v))
print("E3 both gains > -0.15:", all(a > -0.15 for a, _, _ in v))
print("E4 neither above the true-pipeline recipe by > 0.15:", all(a <= TRUE + 0.15 for a, _, _ in v))
print("E5 clean cost <= 1.0 in both:", all(c <= 1.0 for _, _, c in v))
