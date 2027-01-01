"""PSNR-Y after one global shift of the output (protocol_log.md 2026-12-28): is the loss of the 1-image double-image session
a displacement? For each model the mean PSNR-Y over the 200 test images of K:ghost at every integer shift (dx, dy) of the
output on the HR grid, |dx|, |dy| <= R; the shift is the same for all images of a model. Border of 16 px dropped everywhere.
  python sr_shift_eval.py CASE [CASE ...]      writes results/sr_agent/nimg/shift_ghost.json; test numbers not printed"""
import json, os, sys
import numpy as np
import torch
import sr_main as M
import sr_worst as W
import sr_main_conds as MC
from sr_keep import FT, C, log

R, B = 6, 16
OUT = "/hy-tmp/proj/results/sr_agent/nimg/shift_ghost.json"


def grid(fwd, data):
    acc = np.zeros((2 * R + 1, 2 * R + 1))
    for iid, hr, lr in data:
        out, h = fwd(C.t(lr)[None])[0].float(), C.t(hr)
        H, Wd = h.shape[-2:]
        ref = h[:, B:H - B, B:Wd - B]
        for iy, dy in enumerate(range(-R, R + 1)):
            for ix, dx in enumerate(range(-R, R + 1)):
                acc[iy, ix] += float(C.psnr_y(out[:, B + dy:H - B + dy, B + dx:Wd - B + dx], ref, border=1))
    return (acc / len(data)).tolist()


if __name__ == "__main__":
    assert not os.path.exists(OUT), "once"
    ch, m0, m, sd0 = FT.setup()
    fn = dict((n, f) for n, d, f in MC.CONDITIONS)["K:ghost"]
    src, ds = M.test_sets(fn)
    J = dict(R=R, border=B, order="rows dy = -R..R, columns dx = -R..R; out[y + dy, x + dx] against hr[y, x]", models={})
    with torch.no_grad():
        J["models"]["none"] = grid(M.rrdb(m, sd0), src)
        for case in sys.argv[1:]:
            J["models"][case] = grid(M.rrdb(m, W.agent_sd(case, sd0)), src)
            log(case, "done")
    json.dump(J, open(OUT, "w"))
    log("SHIFT DONE")
