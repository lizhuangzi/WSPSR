"""Equal-cost comparison (protocol_log.md 2026-12-22, rules X1-X3): the single reading.
  python code/sr_eq_tab.py RESULT_DIR
Agent = the first complete session of each pipeline (sr_net2.FIRST), its figures from the 2026-12-20 files.
eq = scripted search on that session's degrade.py, scaled to the session's clean loss on the validation images;
full = the same search unscaled. Gain = mean PSNR-Y over the 200 test images minus the original network;
clean cost over the 328 bicubic images. Written before any eq_*.json was fetched."""
import glob, json, os, sys
import numpy as np

M = 0.15
FIRST = ("48ea", "d6cc", "bd5f", "0b88", "919f", "56da", "c72b", "73b4", "1b64", "eb3a")


def slug(n):
    return n.replace(":", "_")


def src(arm):
    assert len(arm["source"]["psnr"]) == 200
    return float(np.mean(arm["source"]["psnr"]))


def clean(arm):
    c = np.concatenate([np.asarray(v["psnr"], float) for _, v in sorted(arm["clean"].items())])
    assert len(c) == 328
    return c


def main(d):
    files = sorted(glob.glob(os.path.join(d, "eq_*.json")))
    assert len(files) == 10, len(files)
    out = ["Equal-cost comparison. Source gain PSNR-Y dB (clean cost on the 328 test images); margin 0.15.",
           f"{'pipeline':20s} | case | agent | eq (a*, matched) | full | stored search_D | agent vs eq | cost eq-agent | full-stored | full-eq"]
    n = {k: 0 for k in ("above", "below", "x2", "x3", "drop", "matched")}
    notes = []
    for f in files:
        J = json.load(open(f))
        p, case = (J["cond"].split(":", 1)[1] if J["cond"].count(":") > 1 else J["cond"]), J["case"]
        assert case in FIRST, case
        if '"failed": true' in json.dumps(J["info"]):
            notes.append(f"{p}: a part of the search failed")
        none = json.load(open(os.path.join(d, f"blind_{slug(p)}.json")))["arms"]["none"]
        n0, c0 = src(none), clean(none)
        g = lambda arm: (src(arm) - n0, float((c0 - clean(arm)).mean()))
        A = json.load(open(os.path.join(d, f"agent_{case}.json")))["arms"]
        ga, ca = g(A["agent"])
        gs, cs = g(A["search_D"])
        ge, ce = g(J["arms"]["eq"])
        gf, cf = g(J["arms"]["full"])
        i = J["info"]
        r = "above" if ga - ge > M else "below" if ge - ga > M else "level"
        n["above"] += r == "above"
        n["below"] += r == "below"
        n["x2"] += abs(ce - ca) <= 0.2
        n["x3"] += abs(gf - gs) <= 0.3
        n["drop"] += gf - ge > M
        n["matched"] += bool(i["matched"])
        out.append(f"{p:20s} | {case} | {ga:5.2f} ({ca:.2f}) | {ge:5.2f} ({ce:.2f}) a*={i['a_star']:.1f} {'m' if i['matched'] else 'NOT matched'}"
                   f" | {gf:5.2f} ({cf:.2f}) | {gs:5.2f} ({cs:.2f}) | {r} | {ce - ca:+.2f} | {gf - gs:+.2f} | {gf - ge:+.2f}")
    x2 = n["x2"] >= 8
    out += ["",
            f"matched on the validation images in {n['matched']} of 10",
            f"X2  test clean cost of eq within 0.2 dB of the session's in {n['x2']} of 10 (needed 8): {'HOLDS' if x2 else 'DOES NOT HOLD'} (expected 65%)",
            f"X1  agent above eq in {n['above']}, below in {n['below']} of 10 (needed >= 6 above, <= 2 below): "
            f"{'HOLDS' if n['above'] >= 6 and n['below'] <= 2 else 'DOES NOT HOLD'} (expected 55%)"
            + ("" if x2 else "  [X2 failed: X1 is not read as an equal-cost comparison]"),
            f"X3  full within 0.3 dB of the stored search_D in {n['x3']} of 10 (needed 8): {'HOLDS' if n['x3'] >= 8 else 'DOES NOT HOLD'} (expected 85%)",
            f"eq below full by more than 0.15 dB in {n['drop']} of 10 (expected >= 6, 70%)"]
    if notes:
        out.append("Notes: " + "; ".join(notes))
    t = "\n".join(out)
    open(os.path.join(os.path.dirname(d.rstrip("/\\")), "eq_reading.txt"), "w", encoding="utf-8").write(t + "\n")
    print(t)


if __name__ == "__main__":
    main(sys.argv[1])
