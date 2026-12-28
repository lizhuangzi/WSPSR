"""Reading of the CDFormer arms (sr_cdformer.py), by the rules fixed in protocol_log.md 2026-12-25. Written before the
result files existed.   python code/sr_cdformer_tab.py RESULT_DIR KEY.json
Gain and clean cost as in sr_main_tab.py (against the original network; 200 source images, 328 clean images)."""
import collections, json, os, sys
import numpy as np
import sr_main_tab as T
d, keyfile = sys.argv[1:3]
key = json.load(open(keyfile)); by = collections.defaultdict(list)
for c, spec in sorted(key.items()): by[spec.split(":", 1)[1]].append(c)
M = T.M; rows = {}
rel = lambda a, b: "above" if a - b > M else "below" if b - a > M else "level"
for name in sorted(by):
    bl = json.load(open(os.path.join(d, f"blind_{T.slug(name)}.json")))["arms"]
    cf = json.load(open(os.path.join(d, f"cdf_{T.slug(name)}.json")))["arms"]
    none = bl["none"]; n_c = T.clean(none)
    def row(arm):
        c = n_c - T.clean(arm)
        return dict(gain=T.src(arm) - T.src(none), cost=float(c.mean()), over3=float((c > 3).mean()), ssim=T.src(arm, "ssim"), lpips=T.src(arm, "lpips"), al=T.src(arm, "psnr_al") - T.src(none, "psnr_al"))
    R = {a: row(bl[a]) for a in T.BLIND}; R.update({a: row(cf[a]) for a in cf})
    ag = [json.load(open(os.path.join(d, f"agent_{x}.json")))["arms"] for x in by[name]]
    R["agent"] = {k: float(np.mean([row(a["agent"])[k] if "agent" in a else 0.0 for a in ag])) for k in ("gain", "cost", "ssim", "lpips", "al")}
    rows[name] = R
cols = ("cdformer_iso", "cdformer_aniso") + T.BLIND + ("agent",)
print("source gain dB (PSNR-Y, against the original network)"); print(f"{'pipeline':20s}" + "".join(f"{c:>15s}" for c in cols))
for n, R in rows.items(): print(f"{n:20s}" + "".join(f"{R[c]['gain']:15.2f}" for c in cols))
print("clean cost dB over 328: " + ", ".join(f"{c} {next(iter(rows.values()))[c]['cost']:.2f}" for c in cols[:-1]))
print("share of clean images losing more than 3 dB: " + ", ".join(f"{c} {next(iter(rows.values()))[c]['over3']:.2f}" for c in cols[:2]))
for c in cols[:2]:
    a_all = collections.Counter(rel(R["agent"]["gain"], R[c]["gain"]) for R in rows.values())
    a_kh = collections.Counter(rel(R["agent"]["gain"], R[c]["gain"]) for n, R in rows.items() if n[0] in "KH")
    vs_d = collections.Counter(rel(R[c]["gain"], R["dcls1" if c.endswith("iso") and not c.endswith("aniso") else "dcls2"]["gain"]) for R in rows.values())
    print(f"{c}: agent against it, all ten {dict(a_all)}; groups K and H {dict(a_kh)} | against the DCLS setting of the same kind {dict(vs_d)}")
best_old = {n: max(R[a]["gain"] for a in T.BLIND) for n, R in rows.items()}
best_new = {n: max(max(R[a]["gain"] for a in T.BLIND), R["cdformer_iso"]["gain"], R["cdformer_aniso"]["gain"]) for n, R in rows.items()}
print("best blind network changes on:", {n: (round(best_old[n], 2), round(best_new[n], 2)) for n in rows if best_new[n] - best_old[n] > 1e-9})
for grp, sel in (("K and H", "KH"), ("O", "O"), ("all", "KHO")):
    print(f"agent against the best of six blind networks, {grp}:", dict(collections.Counter(rel(R["agent"]["gain"], best_new[n]) for n, R in rows.items() if n[0] in sel)),
          "| against the best of four (as in the paper):", dict(collections.Counter(rel(R["agent"]["gain"], best_old[n]) for n, R in rows.items() if n[0] in sel)))
print("LPIPS (lower is better):"); [print(f"{n:20s}" + "".join(f"{R[c]['lpips']:15.3f}" for c in cols)) for n, R in rows.items()]
