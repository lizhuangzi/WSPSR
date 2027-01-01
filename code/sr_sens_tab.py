"""Reading of sr_sens.py, written before any sens_*.json exists on this computer (protocol_log.md 2026-12-28).
  python code/sr_sens_tab.py results/sr_agent <keys>/key_mq26.json
Per pipeline (first session): source gain in PSNR-Y dB over the unedited network on the 200 test images and clean cost on the
328 clean images, for the LLM's edit, the fixed recipe with the session's degrade.py at sampling seed 0 (stored search_D),
the same-seed rerun of the equal-cost round (eq 'full'), seeds 1 and 2, and limits 0.5 / 2.0. Margin 0.15."""
import json, os, sys
import numpy as np
R, key = sys.argv[1], json.load(open(sys.argv[2]))
FIRST = ("48ea", "d6cc", "bd5f", "0b88", "919f", "56da", "c72b", "73b4", "1b64", "eb3a")
MG = 0.15
src = lambda a: float(np.mean(a["source"]["psnr"]))
cl = lambda a: np.concatenate([np.asarray(v["psnr"], float) for _, v in sorted(a["clean"].items())])
verdict = lambda d: "higher" if d > MG else ("lower" if d < -MG else "tied")
n = dict(sp_gain=0, sp_cost=0, verd=0, cost20=0, runs=0, l05_cost=0, l05_gain=0, l05_n=0)
print("pipeline              LLM          seed0        rerun0       seed1        seed2        | lim0.5       lim2.0      (gain (clean cost))")
for c in FIRST:
    name = key[c].split(":", 1)[1]
    slug = name.replace(":", "_")
    J = json.load(open(f"{R}/main/agent_{c}.json"))
    none = json.load(open(f"{R}/main/blind_{slug}.json"))["arms"]["none"]
    S = json.load(open(f"{R}/sens/sens_{slug}.json"))
    E = json.load(open(f"{R}/main/eq_{slug}.json"))
    assert S["case"] == c and E["case"] == c
    n0, c0 = src(none), cl(none)
    g = lambda a: (src(a) - n0, float((c0 - cl(a)).mean()))
    llm, s0, re0 = g(J["arms"]["agent"]), g(J["arms"]["search_D"]), g(E["arms"]["full"])
    seeds = [s0, g(S["arms"]["seed1"]), g(S["arms"]["seed2"])]
    f = lambda t: "%5.2f (%4.2f)" % t
    lim = []
    for L in ("lim0.5", "lim2.0"):
        lim.append("same        " if S["info"][L]["same"] else f(g(S["arms"][L])))
    print(name.ljust(20), f(llm), f(s0), f(re0), f(seeds[1]), f(seeds[2]), "|", lim[0], lim[1],
          "| picks", S["info"]["stored_picked"], S["info"]["seed1"]["picked"], S["info"]["seed2"]["picked"], S["info"]["lim0.5"]["picked"], S["info"]["lim2.0"]["picked"])
    n["sp_gain"] += max(x[0] for x in seeds) - min(x[0] for x in seeds) <= MG
    n["sp_cost"] += max(x[1] for x in seeds) - min(x[1] for x in seeds) <= MG
    v0 = verdict(llm[0] - s0[0])
    n["verd"] += all(verdict(llm[0] - x[0]) == v0 for x in seeds[1:])
    n["cost20"] += sum(llm[1] < x[1] for x in seeds[1:])
    if not S["info"]["lim0.5"]["same"]:
        a = g(S["arms"]["lim0.5"])
        n["l05_n"] += 1
        n["l05_cost"] += a[1] > llm[1]
        n["l05_gain"] += abs(a[0] - s0[0]) <= MG
    else:
        n["l05_cost"] += s0[1] > llm[1]
print()
print(f"E1 spread of gain over three seeds <= {MG} in {n['sp_gain']} of 10 (needed 8; expected 55%)")
print(f"E2 spread of clean cost over three seeds <= {MG} in {n['sp_cost']} of 10 (needed 8; expected 55%)")
print(f"E3 verdict LLM vs fixed recipe (higher / tied / lower) the same for seeds 1 and 2 as for seed 0 in {n['verd']} of 10 (needed 8; expected 60%)")
print(f"E4 LLM clean cost below the fixed recipe's in {n['cost20']} of 20 seed runs (needed 20; expected 80%)")
print(f"E5 limit 0.5: fixed recipe's clean cost above the LLM's in {n['l05_cost']} of 10 (needed 7; expected 55%)")
print(f"E6 limit 0.5: gain within {MG} of the limit-1.0 gain in {n['l05_gain']} of {n['l05_n']} changed picks (needed 6 of 8; expected 60%)")
