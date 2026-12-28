"""Kernel-basis control (protocol_log.md 2026-12-21): the single reading, by the rules U1 to U4 fixed in the log.
  python code/sr_dk_tab.py RESULT_DIR KEY.json
RESULT_DIR holds dk_<slug>.json (sr_dk.py run), blind_<slug>.json and agent_<case>.json; KEY.json is the key of the
2026-12-20 main reading (26 sessions). Gain = mean PSNR-Y over the 200 test images minus the original network.
Clean cost = mean PSNR-Y loss over the 328 bicubic images. "Kernel basis" = the better of the two settings per pipeline.
search_D and agent = mean over the sessions of the pipeline (a session without the arm: search_D skipped, agent = 0)."""
import collections, json, os, sys
import numpy as np

M = 0.15


def slug(n):
    return n.replace(":", "_")


def src(arm):
    assert len(arm["source"]["psnr"]) == 200
    return float(np.mean(arm["source"]["psnr"]))


def clean(arm):
    c = np.concatenate([np.asarray(v["psnr"], float) for _, v in sorted(arm["clean"].items())])
    assert len(c) == 328
    return c


def rel(a, b):
    return "above" if a - b > M else "below" if b - a > M else "level"


def main(d, keyfile):
    key = json.load(open(keyfile))
    by = collections.defaultdict(list)
    for c, spec in sorted(key.items()):
        by[spec.split(":", 1)[1]].append(c)
    assert len(by) == 10, len(by)
    out = ["Kernel-basis control: the fixed back-end fed by a DCLS-estimated kernel (two settings) against the same back-end",
           "fed by the session's degradation program (search_D). Network 1, PSNR-Y dB, margin 0.15.",
           f"{'pipeline':20s} | dcls1  dcls2 | kernel basis (cost) | search_D (n) (cost) | agent | search_D vs kb | agent vs kb | per"]
    cnt = collections.Counter()
    grp = collections.defaultdict(collections.Counter)
    notes = []
    for name in sorted(by):
        none = json.load(open(os.path.join(d, f"blind_{slug(name)}.json")))["arms"]["none"]
        n0, c0 = src(none), clean(none)
        J = json.load(open(os.path.join(d, f"dk_{slug(name)}.json")))
        assert J["cond"] == name, (J["cond"], name)
        g = {a: src(v) - n0 for a, v in J["arms"].items()}
        cost = {a: float((c0 - clean(v)).mean()) for a, v in J["arms"].items()}
        for a, i in J["info"].items():
            if '"failed": true' in json.dumps({k: v for k, v in i.items() if k != 'kernel'}):
                notes.append(f"{name} {a}: {json.dumps({k: v for k, v in i.items() if k != 'kernel'})[:200]}")
        best = max(g, key=g.get)
        sd, sc, ag = [], [], []
        for c in by[name]:
            A = json.load(open(os.path.join(d, f"agent_{c}.json")))
            assert A["cond"].endswith(name), (c, A["cond"])
            if "search_D" in A["arms"]:
                sd.append(src(A["arms"]["search_D"]) - n0)
                sc.append(float((c0 - clean(A["arms"]["search_D"])).mean()))
            ag.append(src(A["arms"]["agent"]) - n0 if "agent" in A["arms"] else 0.0)
        sD, aG = float(np.mean(sd)), float(np.mean(ag))
        r1, r2 = rel(sD, g[best]), rel(aG, g[best])
        cnt["sd_" + r1] += 1
        cnt["ag_" + r2] += 1
        cnt["usable"] += g[best] > M
        grp[name[0]][r1] += 1
        f = lambda a: f"{g[a]:6.2f}" if a in g else "   n/a"
        out.append(f"{name:20s} | {f('search_dcls1')} {f('search_dcls2')} | {g[best]:6.2f} ({cost[best]:.2f}) {best[-5:]} | {sD:6.2f} ({len(sd)}) ({np.mean(sc):.2f}) | {aG:6.2f} | {r1:5s} | {r2:5s} | {J['per']:.4f}")
        if name == "O:white_balance":
            u4 = g[best] > sD
        if name == "O:s_curve":
            sc_above = r1 == "above"
    out.append("")
    u1 = cnt["sd_above"] >= 6 and cnt["sd_below"] <= 1
    out.append(f"U1  search_D above the kernel basis in {cnt['sd_above']} of 10, level in {cnt['sd_level']}, below in {cnt['sd_below']} (needed >= 6 above, <= 1 below): {'HOLDS' if u1 else 'DOES NOT HOLD'}")
    for G in "KH":
        out.append(f"U2-{G}  above in {grp[G]['above']} of 3 (level {grp[G]['level']}, below {grp[G]['below']}) (needed 2): {'HOLDS' if grp[G]['above'] >= 2 else 'DOES NOT HOLD'}")
    out.append(f"      O group: above {grp['O']['above']}, level {grp['O']['level']}, below {grp['O']['below']} of 4 (no rule)")
    out.append(f"U3  kernel basis gain > {M} in {cnt['usable']} of 10 (needed 8): {'HOLDS' if cnt['usable'] >= 8 else 'DOES NOT HOLD'}")
    out.append(f"U4  white balance, kernel basis above search_D: {'HOLDS' if u4 else 'DOES NOT HOLD'}")
    out.append(f"S-curve, search_D above the kernel basis: {'yes' if sc_above else 'no'}")
    out.append(f"No rule: agent (own edit) against the kernel basis: above {cnt['ag_above']}, level {cnt['ag_level']}, below {cnt['ag_below']} of 10")
    out.append("Failed parts: " + ("; ".join(notes) if notes else "none"))
    return "\n".join(out)


if __name__ == "__main__":
    t = main(sys.argv[1], sys.argv[2])
    open(os.path.join(os.path.dirname(os.path.normpath(sys.argv[1])), "dk_reading.txt"), "w").write(t + "\n")
    print(t)
