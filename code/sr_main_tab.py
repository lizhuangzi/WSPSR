"""Main-table round (protocol_log.md 2026-12-18 / 2026-12-19): the single reading, by the rules fixed in the log.
  python code/sr_main_tab.py RESULT_DIR KEY.json
RESULT_DIR holds blind_<slug>.json, base_<slug>.json (sr_main.py blind / base) and agent_<case>.json (sr_main.py agents).
KEY.json: case -> "sr_main_conds:<pipeline>" for the complete sessions. Standard library and numpy only.
Source gain = mean PSNR-Y over the 200 test images minus the original network. Clean cost = mean PSNR-Y loss against the
original network over the 328 bicubic images. Margin 0.15 dB: above / level / below. Agent = mean over the pipeline's complete
sessions; a session without usable weights counts as the original network (gain 0, cost 0) and is named."""
import collections, glob, json, os, sys
import numpy as np

M = 0.15
BLIND = ("bsrnet", "realesrnet", "dcls1", "dcls2")


def slug(n):
    return n.replace(":", "_")


def src(arm, k="psnr"):
    return float(np.mean(arm["source"][k]))


def clean(arm):
    return np.concatenate([np.asarray(v["psnr"], float) for _, v in sorted(arm["clean"].items())])


def rel(a, b):
    return "above" if a - b > M else "below" if b - a > M else "level"


def main(d, keyfile):
    key = json.load(open(keyfile))
    by = collections.defaultdict(list)
    for c, spec in sorted(key.items()):
        by[spec.split(":", 1)[1]].append(c)
    T, named = {}, []
    for name in sorted(by):
        bl = json.load(open(os.path.join(d, f"blind_{slug(name)}.json")))["arms"]
        bs = json.load(open(os.path.join(d, f"base_{slug(name)}.json")))
        none = bl["none"]
        n_c = clean(none)
        assert len(none["source"]["psnr"]) == 200 and len(n_c) == 328, (name, len(none["source"]["psnr"]), len(n_c))

        def row(arm):
            c = n_c - clean(arm)
            return dict(gain=src(arm) - src(none), gain_al=src(arm, "psnr_al") - src(none, "psnr_al"), psnr=src(arm), al=src(arm, "psnr_al"),
                        ssim=src(arm, "ssim"), lpips=src(arm, "lpips"), cost=float(c.mean()), over3=float((c > 3).mean()))

        R = {a: row(bl[a]) for a in bl}
        R.update({a: row(bs["arms"][a]) for a in bs["arms"]})
        zero = dict(R["none"])
        S = collections.defaultdict(list)
        for c in by[name]:
            J = json.load(open(os.path.join(d, f"agent_{c}.json")))
            assert J["cond"].endswith(name), (c, J["cond"])
            for a in ("agent", "search_D", "cmap_D"):
                if a in J["arms"]:
                    S[a].append(row(J["arms"][a]))
                else:
                    named.append((name, c, a, json.dumps(J["info"].get("D" if a != "agent" else "agent", {}))[:200]))
                    if a == "agent":
                        S[a].append(zero)          # counts as the original network
        for a, rows in S.items():
            R[a] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            R[a]["n"] = len(rows)
            R[a]["each"] = [round(r["gain"], 2) for r in rows]
        R["_info"] = bs.get("info", {})
        T[name] = R

    cols = ("none",) + BLIND + ("zssr", "cmap_true", "cmap_D", "agent", "search_D", "true_search")
    for title, k, f in (("source gain, PSNR-Y dB (none = absolute)", "gain", "%6.2f"), ("gain on aligned PSNR-Y dB", "gain_al", "%6.2f"),
                        ("clean cost dB over 328 bicubic images", "cost", "%6.2f"), ("share of clean images losing more than 3 dB", "over3", "%6.2f"),
                        ("SSIM-Y on source", "ssim", "%6.3f"), ("LPIPS on source", "lpips", "%6.3f")):
        print("\n" + title)
        print("%-20s" % "" + "".join("%12s" % c for c in cols))
        for name, R in T.items():
            print("%-20s" % name + "".join("%12s" % ((f % (R[c]["psnr"] if (k == "gain" and c == "none") else R[c][k])) if c in R else "-") for c in cols))
    print("\nsessions per pipeline and their gains:")
    for name, R in T.items():
        print("  %-20s agent n=%d %s   search_D n=%s %s" % (name, R["agent"]["n"], R["agent"]["each"], R.get("search_D", {}).get("n"), R.get("search_D", {}).get("each")))
    print("named (missing or failed parts):", named or "none")

    def count(names, f):
        r = [(n, f(T[n])) for n in names]
        return sum(1 for _, x in r if x == "above"), sum(1 for _, x in r if x == "level"), sum(1 for _, x in r if x == "below"), r

    G = {g: [n for n in T if n.startswith(g + ":")] for g in "KHO"}
    best = lambda R, k="gain": max(R[b][k] for b in BLIND)
    print("\nR1 agent against the best blind network (plain PSNR), above/level/below:")
    for g in "OKH":
        a, l, b, r = count(G[g], lambda R: rel(R["agent"]["gain"], best(R)))
        print("  %s: %d/%d/%d of %d  %s" % (g, a, l, b, len(G[g]), r))
    a1 = count(G["O"], lambda R: rel(R["agent"]["gain"], best(R)))[0]
    print("  R1 holds (above in >= 3 of 4 O):", a1 >= 3)
    a2, _, _, r2 = count(G["O"], lambda R: rel(R["agent"]["gain_al"], best(R, "gain_al")))
    a3, _, _, r3 = count([n for n in G["O"] if "cmap_D" in T[n]], lambda R: rel(R["agent"]["gain"], R["cmap_D"]["gain"]))
    print("R2 on O: agent against best blind on aligned PSNR: above in %d  %s" % (a2, r2))
    print("         agent against cmap of its own D on plain PSNR: above in %d  %s" % (a3, r3))
    print("  R2 holds (>= 3 of 4 on both):", a2 >= 3 and a3 >= 3)
    keep = [n for n in T if T[n]["agent"]["cost"] <= 1.0]
    print("R3 agent mean clean cost <= 1.0 dB in %d of %d; R3 holds (>= 9 of 10): %s; outside: %s" % (
        len(keep), len(T), len(keep) >= 9, [(n, round(T[n]["agent"]["cost"], 2)) for n in T if n not in keep]))
    print("   blind networks with clean cost > 1.0 dB (first pipeline's clean figures; the same in all):",
          {b: round(next(iter(T.values()))[b]["cost"], 2) for b in BLIND})
    has = [n for n in T if "search_D" in T[n]]
    a, l, b, r = count(has, lambda R: rel(R["agent"]["gain"], R["search_D"]["gain"]))
    print("R4 agent against search_D: above/level/below %d/%d/%d of %d  %s" % (a, l, b, len(has), r))
    a, l, b, r = count(has, lambda R: rel(R["search_D"]["gain"], R["true_search"]["gain"]))
    print("   search_D against true_search: %d/%d/%d  shortfall dB %s" % (a, l, b, [(n, round(T[n]["true_search"]["gain"] - T[n]["search_D"]["gain"], 2)) for n in has]))
    near = [n for n in T if T[n]["true_search"]["gain"] - T[n]["agent"]["gain"] <= 0.5]
    print("   agent within 0.5 dB of true_search in %d of %d" % (len(near), len(T)))
    print("\nexpectations to check by hand against the log: R1 75%; R2 45%; K >= 2/3 70%; H >= 2/3 50%; all four blind clean cost > 1.0 60%;"
          " R3 55%; all 26 usable 60% (altered from 30); level with search_D in >= 6/10 60%, above in >= 3/10 15%;"
          " within 0.5 dB of true_search in >= 6/10 45%; S-curve missed 50% (per-session search_D against true_search, see 'each').")
    sc = [n for n in T if "s_curve" in n]
    if sc and "search_D" in T[sc[0]]:
        R = T[sc[0]]
        print("   S-curve: true_search gain %.2f, search_D per session %s" % (R["true_search"]["gain"], R["search_D"]["each"]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
