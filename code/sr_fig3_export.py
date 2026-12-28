"""Figure 3: write the output images named by the selection file (sr_fig3_select.py). GPU only, no training.
For each entry: source LR, unedited network, the blind network, the session's edited weights, HR. Each recomputed
PSNR-Y is compared with the stored per-image value; the largest difference is printed.
  python sr_fig3_export.py SPEC.json OUTDIR"""
import json, os, sys
import numpy as np
import torch
from PIL import Image
import sr_main as M
from sr_main import W, A, FT, C, B, MC, log


def blind_net(n):
    if n == "realesrnet":
        import spandrel
        p = os.path.join(os.environ.get("IQA_STORE", "/hy-tmp/iqa_edit"), "sr_art", "w", "RealESRNet_x4plus.pth")
        return B._eval(spandrel.ModelLoader().load_from_file(p).model)
    return B.load(n)


@torch.no_grad()
def main(specfile, out):
    spec = json.load(open(specfile))
    ch, m0, m, sd0 = FT.setup()
    ds = W.sets()
    hrset = ds["BSD100_HR"] + ds["Urban100_HR"]
    fns = {n: f for n, d, f in MC.CONDITIONS}
    png = lambda x, p: Image.fromarray((x.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()).save(p)
    worst = 0.0
    for e in spec:
        d = os.path.join(out, e["cond"].replace(":", "_")); os.makedirs(d, exist_ok=True)
        src = A.apply(fns[e["cond"]], [hrset[i] for i in e["idx"]], "main")
        net = blind_net(e["blind"])
        arms = dict(none=M.rrdb(m, sd0), agent=M.rrdb(m, W.agent_sd(e["case"], sd0)), blind=lambda x: net(x))
        for j, (iid, hr, lr) in enumerate(src):
            i = e["idx"][j]; h = C.t(hr)
            Image.fromarray(lr).save(os.path.join(d, f"{i:03d}_lr.png")); Image.fromarray(hr).save(os.path.join(d, f"{i:03d}_hr.png"))
            for a, f in arms.items():
                o = f(C.t(lr)[None])[0].float()
                p = float(C.psnr_y(o, h)); worst = max(worst, abs(p - e["psnr"][a][j]))
                png(o, os.path.join(d, f"{i:03d}_{a}.png"))
        del net; torch.cuda.empty_cache()
        log(e["cond"], "written; largest PSNR difference so far %.4f" % worst)
    log("FIG3 DONE; largest difference from the stored per-image PSNR-Y: %.4f dB" % worst)


if __name__ == "__main__":
    main(*sys.argv[1:])
