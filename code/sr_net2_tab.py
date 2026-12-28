"""Second-network round (protocol_log.md 2026-12-19): the single reading, by the rules T1 to T3 fixed in the log.
  python code/sr_net2_tab.py RESULT_DIR
RESULT_DIR holds net2_<slug>.json (sr_net2.py run), blind_<slug>.json, base_<slug>.json and agent_<case>.json.
Gain = mean PSNR-Y over the 200 test images minus the unchanged network of the same architecture. Clean cost = mean
PSNR-Y loss on the 328 bicubic images against that network. Shortfall = true_search gain minus search_D gain. Margin 0.15 dB."""
import glob, json, os, sys
import numpy as np

M = 0.15


def src(arm):
    assert len(arm["source"]["psnr"]) == 200
    return float(np.mean(arm["source"]["psnr"]))


def clean(arm):
    c = np.concatenate([np.asarray(v["psnr"], float) for _, v in sorted(arm["clean"].items())])
    assert len(c) == 328
    return c


def main(d):
    rows, out = [], []
    for f in sorted(glob.glob(os.path.join(d, "net2_*.json"))):
        J = json.load(open(f))
        name, case, a2 = J["cond"], J["case"], J["arms"]
        s = os.path.basename(f)[5:-5]
        n2, c2 = src(a2["none2"]), clean(a2["none2"])
        r = dict(name=name, case=case, per2=J["per"], none2=n2, t2=src(a2["true_search2"]) - n2, t2c=float((c2 - clean(a2["true_search2"])).mean()))
        r["d2"] = src(a2["search_D2"]) - n2 if "search_D2" in a2 else None
        r["d2c"] = float((c2 - clean(a2["search_D2"])).mean()) if "search_D2" in a2 else None
        none1 = json.load(open(os.path.join(d, f"blind_{s}.json")))["arms"]["none"]
        b1 = json.load(open(os.path.join(d, f"base_{s}.json")))["arms"]
        ag = json.load(open(os.path.join(d, f"agent_{case}.json")))
        assert ag["cond"].endswith(name), (case, ag["cond"])
        r["none1"], r["t1"] = src(none1), src(b1["true_search"]) - src(none1)
        r["d1"] = src(ag["arms"]["search_D"]) - src(none1) if "search_D" in ag["arms"] else None
        r["fail"] = json.dumps({k: v for k, v in J["info"].items() if "failed" in v})[:200]
        rows.append(r)
    assert len(rows) == 10, len(rows)
    f2 = lambda x: "  n/a" if x is None else f"{x:6.2f}"
    out.append("Second network (SwinIR-M x4) against network 1 (RRDB), the same session's degradation program D. PSNR-Y dB.")
    out.append(f"{'pipeline':20s} case | none1  none2 | net1: D  true short | net2: D  true short  costD costT | T2")
    t1 = t2 = t3 = e4 = 0
    for r in rows:
        sh1 = None if r["d1"] is None else r["t1"] - r["d1"]
        sh2 = None if r["d2"] is None else r["t2"] - r["d2"]
        a = r["d2"] is not None and r["d2"] > M
        b = sh1 is not None and sh2 is not None and sh2 <= sh1 + 0.3
        c = r["d2c"] is not None and r["d2c"] <= 1.0
        e = abs(r["t2"] - r["t1"]) <= 0.5
        t1, t2, t3, e4 = t1 + a, t2 + b, t3 + c, e4 + e
        out.append(f"{r['name']:20s} {r['case']} | {r['none1']:5.2f}  {r['none2']:5.2f} | {f2(r['d1'])} {f2(r['t1'])} {f2(sh1)} | {f2(r['d2'])} {f2(r['t2'])} {f2(sh2)} {f2(r['d2c'])} {f2(r['t2c'])} | "
                   f"{'yes' if b else 'no'}{'' if a else '  (T1 no)'}{'' if c else '  (T3 no)'} {r['fail'] if r['fail'] != '{}' else ''}")
    out.append("")
    out.append(f"T1  search_D2 gain > {M} in {t1} of 10 (needed 8): {'HOLDS' if t1 >= 8 else 'DOES NOT HOLD'}")
    out.append(f"T2  shortfall2 <= shortfall1 + 0.3 in {t2} of 10 (needed 7): {'HOLDS' if t2 >= 7 else 'DOES NOT HOLD'}")
    out.append(f"T3  clean cost of search_D2 <= 1.0 in {t3} of 10 (needed 9): {'HOLDS' if t3 >= 9 else 'DOES NOT HOLD'}")
    out.append(f"Expectation 4: true_search2 gain within 0.5 dB of the RRDB true_search gain in {e4} of 10 (expected at least 6)")
    out.append(f"seconds per step on network 2: {rows[0]['per2']:.4f}")
    txt = "\n".join(out)
    open(os.path.join(os.path.dirname(d.rstrip('/\\')), "net2_reading.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1])
