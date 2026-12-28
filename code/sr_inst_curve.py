"""SR project, stage 1: the installer curve (protocol_log.md, plan frozen 2026-12-08). RRDB x4, true degradations, no agent.

  python sr_inst_curve.py check     self-test on fit images only (the site-restricted re-solve equals the pilot tool's re-solve)
  python sr_inst_curve.py run       per condition: edits (5 image counts x 3 layer sets, timed 3 times) and fine-tunings
                                    (8 budgets x 2 rates, one long run), all scored on select
  python sr_inst_curve.py gate      the rule G-inst on select; writes gate.json
  python sr_inst_curve.py confirm   only if gate.json says pass: the chosen setting once on BSD100 and Urban100

Time of an edit: from "synthesised pairs in hand" to "weights in memory": crops, reference passes of the original network,
the solves. Time of a fine-tuning: its training steps only. The synthesis of the pairs is counted for neither and is timed
apart (deviation logged on 2026-12-08 after the self-test: for two conditions it runs on the CPU and takes seconds per image).
"""
import csv, json, os, sys
import numpy as np
import torch
import sr_common as C
import sr_blur_small as S
import sr_blur_ft as FT
import sr_shift_s0 as Z

sys.path.insert(0, "/hy-tmp/pilot/shared")
import resolve as R

OUT = os.environ.get("SRI_OUT", "/hy-tmp/proj/results/sr_agent/inst")
CONDS = ["narrow_N0", "narrow_N5", "wide_N0", "wide_N5", "O1_chroma", "O2_sharp", "O3_corr", "O4_double"]
OUTSIDE = CONDS[4:]
NS = [2, 4, 8, 16, 50]
LAYERS = {"all": list(range(23)), "ends": [0, 1, 2, 3, 4, 5, 17, 18, 19, 20, 21, 22], "in": None}
BUDGETS, RATES, LONG = [5, 10, 15, 20, 30, 50, 100, 300], [3e-4, 1e-3], (900, 3e-4)
LAM, REPEATS, TMAX = 1e-2, 3, 30.0
log = S.log


def clone(m):
    return {k: v.clone() for k, v in m.state_dict().items()}


def resolve_sites(net, net0, xd, xc, ys, layers):
    """R.resolve (ridge 1e-2 everywhere) restricted to a set of blocks; layers "in": the first convolution only."""
    conv = net.model[0]
    G, B = R._new(3, 64)
    for a, c in zip(xd, xc):
        R._gram(G, B, a, (net0.model[0](c) - conv(a))[0])
    R._add(conv, R._solve(G, B, LAM))
    if layers == "in":
        return
    blocks = LAYERS[layers]
    sub, sub0 = net.model[1].sub, net0.model[1].sub
    fd, fc = [net.model[0](a) for a in xd], [net0.model[0](c) for c in xc]
    cd, cc = list(fd), list(fc)
    for i in range(23):
        if i not in blocks:
            for j in range(len(cd)):
                cc[j], cd[j] = sub0[i](cc[j]), sub[i](cd[j])
            continue
        conv, box = sub[i].RDB3.conv5[0], {}
        hook = conv.register_forward_hook(lambda mod, inp, out: box.update(z=inp[0]))
        G, B = R._new(conv.in_channels, 64)
        for j in range(len(cd)):
            cc[j] = sub0[i](cc[j])
            out = sub[i](cd[j])
            R._gram(G, B, box["z"], (cc[j] - out)[0])
        hook.remove()
        R._add(conv, R._solve(G, B, LAM), gain=0.04)
        for j in range(len(cd)):
            cd[j] = sub[i](cd[j])
    conv = sub[23]
    G, B = R._new(64, 64)
    for j in range(len(cd)):
        R._gram(G, B, cd[j], ((fc[j] + sub0[23](cc[j])) - (fd[j] + conv(cd[j])))[0])
    R._add(conv, R._solve(G, B, LAM))
    del fd, fc, cd, cc
    conv, box = net.model[10], {}
    hook = conv.register_forward_hook(lambda mod, inp, out: box.update(z=inp[0]))
    G, B = R._new(conv.in_channels, 3)
    for a, yy in zip(xd, ys):
        out = net(a)[0]
        R._gram(G, B, box["z"], yy - out)
    hook.remove()
    R._add(conv, R._solve(G, B, LAM))


def synth(fit, spec):
    """The 50 synthesised fit pairs and the seconds it took to make them."""
    t0 = FT.sync()
    dfit = [(iid, hr, Z.degrade(hr, spec, f"fit/{iid}")) for iid, hr, _ in fit]
    return dfit, FT.sync() - t0


def edit(m, m0, sd0, fit, dfit, n, layers):
    """One timed edit from the first n synthesised fit pairs. Returns (state dict, seconds)."""
    m.load_state_dict(sd0)
    t0 = FT.sync()
    xd, xc, ys = S.fit_inputs(S.IDENT, dfit[:n], fit[:n])
    resolve_sites(m, m0, xd, xc, ys, layers)
    sd = clone(m)
    sec = FT.sync() - t0
    del xd, xc, ys
    torch.cuda.empty_cache()
    return sd, sec


def finetune(m, sd0, data, budget, lr, per):
    """Fine-tuning of all weights for about `budget` seconds. Returns (state dict or None, info)."""
    n = max(1, int(budget / per))
    try:
        sd, i = FT.train(m, sd0, None, data, n, lr)
    except AssertionError:
        for p in m.parameters():
            p.requires_grad_(False)
        return None, dict(steps=n, lr=lr, seconds=float("nan"), failed=True)
    if not all(torch.isfinite(v).all() for v in sd.values()):
        return None, dict(steps=n, lr=lr, seconds=i["seconds"], failed=True)
    return sd, i


def score(m, sd, data):
    m.load_state_dict(sd)
    return S.scores(m, S.IDENT, data)[:, 0]


def write(path, header, rows):
    with open(path + ".part", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    os.replace(path + ".part", path)


# ---------------------------------------------------------------- stages

def check():
    ch, m0, m, sd0 = FT.setup()
    fit = S.load_set("fit")[:4]
    spec = Z.CONDS["O2_sharp"]
    dfit, syn = synth(fit, spec)
    log("check: synthesis of 4 pairs", round(syn, 1), "s")
    net = R.load()
    assert all(torch.equal(v, sd0[k]) for k, v in net.state_dict().items()), "the pilot tool loads another network"
    R.resolve(net, [(hr, lr) for _, hr, lr in dfit])
    ref = net.state_dict()
    sd, sec = edit(m, m0, sd0, fit, dfit, 4, "all")
    d = max(float((sd[k] - ref[k]).abs().max()) for k in sd)
    ch_ = sorted(k for k in sd if not torch.equal(sd[k], sd0[k]))
    log("check: max abs difference to R.resolve", d, "seconds", round(sec, 1), "changed tensors", len(ch_))
    sel3 = Z.degraded(S.load_set("select")[:3], "select", spec)
    gap = float(np.abs(score(m, sd, sel3) - score(m, {k: v.clone() for k, v in ref.items()}, sel3)).max())
    log("check: largest per-image score difference to R.resolve on select[:3]", gap)
    assert gap < 0.02 and len(ch_) == 52, (d, gap, len(ch_))
    for lay, want in (("ends", 30), ("in", 2)):
        sd, sec = edit(m, m0, sd0, fit, dfit, 4, lay)
        k = sum(1 for k in sd if not torch.equal(sd[k], sd0[k]))
        log("check:", lay, "changed tensors", k, "seconds", round(sec, 1))
        assert k == want, (lay, k)
    per = Z.step_time(m, sd0, S.load_set("fit"))
    data = Z.Pairs(dfit)
    sdf, i = finetune(m, sd0, data, 3, 3e-4, per)
    assert sdf is not None and any(not torch.equal(sdf[k], sd0[k]) for k in sd0)
    sel = Z.degraded(S.load_set("select")[:3], "select", spec)
    log("check: step seconds", round(per, 3), "FT 3 s:", i["steps"], "steps", round(i["seconds"], 2), "s; select[:3] none / edit(4, all) / FT",
        [round(float(score(m, x, sel).mean()), 2) for x in (sd0, edit(m, m0, sd0, fit, dfit, 4, "all")[0], sdf)])
    log("CHECK PASSED")


def run():
    os.makedirs(OUT, exist_ok=True)
    ch, m0, m, sd0 = FT.setup()
    fit, sel = S.load_set("fit"), S.load_set("select")
    per = Z.step_time(m, sd0, fit)
    log("step seconds", round(per, 4))
    for cond in CONDS:
        pj = os.path.join(OUT, f"{cond}.json")
        if os.path.exists(pj):
            continue
        spec, rows, info = Z.CONDS[cond], [], dict(step_seconds=per, edits=[], ft=[])
        dsel = Z.degraded(sel, "select", spec)

        def rec(method, p):
            for (iid, _, _), v in zip(dsel, p):
                rows.append([cond, method, iid, v])
            return float(np.mean(p))

        info["none"] = rec("none", score(m, sd0, dsel))
        dfit, info["synthesis_seconds_50"] = synth(fit, spec)
        edit(m, m0, sd0, fit, dfit, 2, "all")                              # warm-up, not timed
        for lay in LAYERS:
            for n in NS:
                secs = []
                for _ in range(REPEATS):
                    sd, s = edit(m, m0, sd0, fit, dfit, n, lay)
                    secs.append(s)
                v = rec(f"edit_{lay}_{n}", score(m, sd, dsel))
                info["edits"].append(dict(layers=lay, n=n, seconds=secs, median=float(np.median(secs)), select=v))
                log(cond, "edit", lay, n, "s", [round(x, 1) for x in secs], "select", round(v, 3), "none", round(info["none"], 3))
                del sd
        data = Z.Pairs(dfit)
        for b, lr in [(b, lr) for b in BUDGETS for lr in RATES] + [LONG]:
            sd, i = finetune(m, sd0, data, b, lr, per)
            v = rec(f"ft_{b}_{lr:g}", score(m, sd, dsel)) if sd is not None else float("nan")
            info["ft"].append(dict(budget=b, lr=lr, steps=i["steps"], seconds=i["seconds"], select=v, failed=sd is None))
            log(cond, "FT", b, lr, "steps", i["steps"], "s", round(i["seconds"], 1), "select", round(v, 3))
            del sd
        del data, dfit
        torch.cuda.empty_cache()
        write(os.path.join(OUT, f"{cond}.csv"), ["cond", "method", "image", "psnr_y"], rows)
        json.dump(info, open(pj, "w"), indent=1)
    log("RUN DONE")


def matched(info, T):
    """Fine-tuning runs to compare with an edit of T seconds: the smallest budget whose runs all took at least T seconds."""
    for b in BUDGETS + [LONG[0]]:
        r = [f for f in info["ft"] if f["budget"] == b and not f["failed"]]
        if r and all(f["seconds"] >= T for f in r):
            return b, r
    return None, []


def gate():
    I = {c: json.load(open(os.path.join(OUT, f"{c}.json"))) for c in CONDS}
    table, res = {}, []
    for lay in LAYERS:
        for n in NS:
            per = {}
            for c in CONDS:
                e = next(x for x in I[c]["edits"] if x["layers"] == lay and x["n"] == n)
                w50 = next(x for x in I[c]["edits"] if x["layers"] == "all" and x["n"] == 50)["select"]
                b, r = matched(I[c], e["median"])
                f = max(x["select"] for x in r) if r else float("nan")
                none = I[c]["none"]
                ok = bool(e["median"] <= TMAX and r and e["select"] - f >= 0.1 and w50 - e["select"] <= 0.3
                          and e["select"] - none >= 0.5 * (w50 - none))
                per[c] = dict(seconds=e["median"], edit=e["select"], ft_budget=b, ft=f, w50=w50, none=none, ok=ok)
            k_out, k_all = sum(per[c]["ok"] for c in OUTSIDE), sum(per[c]["ok"] for c in CONDS)
            table[f"{lay}_{n}"] = dict(per=per, outside=k_out, all=k_all)
            res.append((k_out >= 3, k_all, -float(np.median([per[c]["seconds"] for c in CONDS])), lay, n))
            log("gate", lay, n, "outside", k_out, "of 4; all", k_all, "of 8")
    passing = sorted(r for r in res if r[0])
    chosen = dict(layers=passing[-1][3], n=passing[-1][4]) if passing else None      # most conditions, then the shortest time
    out = dict(passed=bool(passing), chosen=chosen, secondary_6_of_8=[f"{r[3]}_{r[4]}" for r in res if r[1] >= 6], table=table)
    json.dump(out, open(os.path.join(OUT, "gate.json"), "w"), indent=1)
    log("GATE", "PASS" if passing else "FAIL", chosen)


def confirm():
    g = json.load(open(os.path.join(OUT, "gate.json")))
    assert g["passed"], "the gate did not pass: no test image is scored"
    path = os.path.join(OUT, "confirm.csv")
    assert not os.path.exists(path), "scored once"
    lay, n = g["chosen"]["layers"], g["chosen"]["n"]
    ch, m0, m, sd0 = FT.setup()
    fit = S.load_set("fit")
    tests = {s: S.load_set(s) for s in Z.SETS}
    per = Z.step_time(m, sd0, fit)
    rows, info = [], dict(chosen=g["chosen"], step_seconds=per, conds={})
    for cond in CONDS:
        spec, b = Z.CONDS[cond], g["table"][f"{lay}_{n}"]["per"][cond]["ft_budget"]
        dfit, _ = synth(fit, spec)
        nets = dict(none=sd0, edit=edit(m, m0, sd0, fit, dfit, n, lay)[0], w50=edit(m, m0, sd0, fit, dfit, 50, "all")[0])
        I = dict(ft_budget=b)
        if b is not None:
            data = Z.Pairs(dfit)
            for lr in RATES if b != LONG[0] else [LONG[1]]:
                sd, i = finetune(m, sd0, data, b, lr, per)
                I[f"ft_{lr:g}_seconds"] = i["seconds"]
                if sd is not None:
                    nets[f"ft_{lr:g}"] = sd
            del data
        for s in Z.SETS:
            d = Z.degraded(tests[s], s, spec)
            for k, sd in nets.items():
                p = score(m, sd, d)
                I[f"{s}/{k}"] = float(p.mean())
                rows += [[cond, s, k, iid, v] for (iid, _, _), v in zip(d, p)]
        info["conds"][cond] = I
        log(cond, json.dumps(I))
        del nets
        torch.cuda.empty_cache()
    write(path, ["cond", "set", "method", "image", "psnr_y"], rows)
    json.dump(info, open(os.path.join(OUT, "confirm.json"), "w"), indent=1)
    log("CONFIRM DONE")


if __name__ == "__main__":
    dict(check=check, run=run, gate=gate, confirm=confirm)[sys.argv[1]]()
