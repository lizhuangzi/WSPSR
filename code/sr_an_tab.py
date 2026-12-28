"""Round sr_an (protocol_log.md 2026-12-23): the single reading of the three Astra sessions without a degradation program.
  python code/sr_an_tab.py RESULT_DIR KEY_AN.json KEY_MQ26.json
Gain = mean PSNR-Y over the 200 test images minus the original network; clean cost over the 328 bicubic images.
Written before any agent_<case>.json of the round exists."""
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


def main(d, kn, kq):
    kn, kq = json.load(open(kn)), json.load(open(kq))
    pipe = lambda s: s.split(":", 1)[1]
    astra = collections.defaultdict(list)
    for c, s in kq.items():
        astra[pipe(s)].append(c)
    out = ["Astra sessions without a degradation program (one per pipeline). Source gain PSNR-Y dB (clean cost); margin 0.15.",
           f"{'pipeline':14s} | no-D case gain (cost) | Astra with-D sessions gain (cost) | zssr | lowest with-D minus no-D"]
    n = collections.Counter()
    tone = None
    for c, s in sorted(kn.items(), key=lambda t: pipe(t[1])):
        p = pipe(s)
        none = json.load(open(os.path.join(d, f"blind_{slug(p)}.json")))["arms"]["none"]
        n0, c0 = src(none), clean(none)
        g = lambda arm: (src(arm) - n0, float((c0 - clean(arm)).mean()))
        J = json.load(open(os.path.join(d, f"agent_{c}.json")))
        assert J["cond"].endswith(p)
        gn, cn = g(J["arms"]["agent"])
        A = [g(json.load(open(os.path.join(d, f"agent_{x}.json")))["arms"]["agent"]) for x in sorted(astra[p])]
        z = g(json.load(open(os.path.join(d, f"base_{slug(p)}.json")))["arms"]["zssr"])
        low = min(a[0] for a in A)
        n["y1"] += low - gn > M
        n["gain"] += gn > M
        n["cost"] += cn <= 1.0
        if p.endswith("s_curve"):
            tone = gn
        out.append(f"{p:14s} | {c} {gn:5.2f} ({cn:.2f}) | " + " ".join(f"{a:.2f} ({b:.2f})" for a, b in A)
                   + f" | {z[0]:5.2f} ({z[1]:.2f}) | {low - gn:+.2f}")
    out += ["",
            f"Y1  lowest with-D session above the no-D session by > 0.15 in {n['y1']} of 3 (needed 3): {'HOLDS' if n['y1'] == 3 else 'DOES NOT HOLD'} (expected 75%)",
            f"no-D gain > 0.15 in {n['gain']} of 3 (expected >= 1, 60%); clean cost <= 1.0 in {n['cost']} of 3 (expected all, 80%)",
            f"no-D on the tone curve above 1 dB: {'yes' if tone is not None and tone > 1 else 'no'} (expected 25%)"]
    t = "\n".join(out)
    open(os.path.join(os.path.dirname(d.rstrip("/\\")), "an_reading.txt"), "w", encoding="utf-8").write(t + "\n")
    print(t)


if __name__ == "__main__":
    main(*sys.argv[1:4])
