"""SRTTA baseline (protocol_log.md 2026-12-21): the single reading, by the rules V1 to V4 fixed in the log.
  python code/sr_srtta_tab.py RESULT_DIR KEY.json
Gain of every arm = against its own unchanged network (edsr_none for the EDSR arms, none of blind_<slug>.json for RRDB).
SRTTA best = the highest own-base gain over the four SRTTA arms. Agent = mean over the sessions (missing weights = 0)."""
import collections, json, os, sys
import numpy as np

M = 0.15
ARMS = ("srtta_edsr", "srtta_rrdb", "srtta_edsr_online", "srtta_rrdb_online")


def slug(n):
    return n.replace(":", "_")


def src(arm):
    assert len(arm["source"]["psnr"]) == 200
    return float(np.mean(arm["source"]["psnr"]))


def clean(arm):
    c = np.concatenate([np.asarray(v["psnr"], float) for _, v in sorted(arm["clean"].items())])
    assert len(c) == 328
    return c


def main(d, keyfile):
    key = json.load(open(keyfile))
    by = collections.defaultdict(list)
    for c, spec in sorted(key.items()):
        by[spec.split(":", 1)[1]].append(c)
    assert len(by) == 10
    out = ["SRTTA baseline. Own-base gain PSNR-Y dB (clean cost in brackets); margin 0.15.",
           f"{'pipeline':20s} | edsr0 rrdb0 | edsr20        rrdb20        edsr_online   rrdb_online   | best  | agent | agent vs best | no-degradation of 20 (edsr/rrdb) | steps20"]
    cnt, notes = collections.Counter(), []
    for name in sorted(by):
        J = json.load(open(os.path.join(d, f"srtta_{slug(name)}.json")))
        assert J["cond"] == name
        none = json.load(open(os.path.join(d, f"blind_{slug(name)}.json")))["arms"]["none"]
        base = {"edsr": J["arms"]["edsr_none"], "rrdb": none}
        g, cost = {}, {}
        for a in ARMS:
            b = base[a.split("_")[1]]
            g[a] = src(J["arms"][a]) - src(b)
            cost[a] = float((clean(b) - clean(J["arms"][a])).mean())
        best = max(g.values())
        ag = float(np.mean([(lambda A: src(A["arms"]["agent"]) - src(none) if "agent" in A["arms"] else 0.0)(json.load(open(os.path.join(d, f"agent_{c}.json")))) for c in by[name]]))
        r = "above" if ag - best > M else "below" if best - ag > M else "level"
        cnt[r] += 1
        cnt["usable"] += best > M
        cnt["usable_" + name[0]] += best > M
        cnt["v4"] += cost["srtta_edsr"] <= 1.0 and cost["srtta_rrdb"] <= 1.0
        nod = []
        for b in ("edsr", "rrdb"):
            t = J["info"]["srtta_" + b]["types"]
            nod.append(sum(1 for x in t if not x) if (t and isinstance(t[0], list)) else f"types={json.dumps(t)[:60]}")
        if name[0] == "O" and all(isinstance(x, int) for x in nod):
            cnt["nod_O"] += max(nod) >= 10
        for k, v in J["info"].items():
            if "failed" in json.dumps(v):
                notes.append(f"{name} {k}")
        out.append(f"{name:20s} | {src(base['edsr']):5.2f} {src(none):5.2f} | " + " ".join(f"{g[a]:6.2f} ({cost[a]:5.2f})" for a in ARMS)
                   + f" | {best:5.2f} | {ag:5.2f} | {r:5s} | {nod[0]}/{nod[1]} | {J['info']['srtta_edsr']['steps']}/{J['info']['srtta_rrdb']['steps']}")
    out += ["", f"V1  agent above SRTTA best in {cnt['above']} of 10, level {cnt['level']}, below {cnt['below']} (needed 7): {'HOLDS' if cnt['above'] >= 7 else 'DOES NOT HOLD'}",
            f"V2  SRTTA best gain > {M} in {cnt['usable']} of 10 (needed 5): {'HOLDS' if cnt['usable'] >= 5 else 'DOES NOT HOLD'}",
            f"V3  group H: SRTTA best gain > {M} in {cnt['usable_H']} of 3 (needed 2): {'HOLDS' if cnt['usable_H'] >= 2 else 'DOES NOT HOLD'}   (K: {cnt['usable_K']} of 3, O: {cnt['usable_O']} of 4)",
            f"V4  clean cost of both 20-image arms <= 1.0 in {cnt['v4']} of 10 (needed 10): {'HOLDS' if cnt['v4'] == 10 else 'DOES NOT HOLD'}",
            f"Classifier: no degradation predicted on at least half of the 20 target images in {cnt['nod_O']} of 4 O pipelines (expected >= 2 at 40%)",
            "Failed parts: " + ("; ".join(notes) if notes else "none")]
    return "\n".join(out)


if __name__ == "__main__":
    t = main(sys.argv[1], sys.argv[2])
    open(os.path.join(os.path.dirname(os.path.normpath(sys.argv[1])), "srtta_reading.txt"), "w").write(t + "\n")
    print(t)
