"""SR project: gradient fine-tuning reference for the staged run (protocol_log.md 2026-12-13).

  python sr_ft_ref.py run    for the 7 shifted pipelines of the staged run: fine-tuning of all weights (Adam, L1, 1000 steps,
                             batch 16 of 64 x 64 LR patches, cosine schedule: sr_blur_ft.train as it is) on the 50 fit images,
                             (a) with the true pipeline, learning rate 1e-4; (b) with the stage-1 model of the pipeline,
                             1e-4; (c) vignetting only: whole frames, batch 1, with the true pipeline and with the model;
                             (d) the true pipeline at 3e-5 and 3e-4. Dev PSNR-Y under the pipeline and on clean input.
                             Results are written after every run.
"""
import json, os, sys
import numpy as np
import torch
import sr_common as C
import sr_blur_small as S
import sr_blur_ft as FT
import sr_inst_curve as I
import sr_agent_r1 as A
import sr_auth as AU

P, OUT = "/hy-tmp/pilot", "/hy-tmp/proj/results/sr_agent/join"
log = S.log
PP, BATCH = 64, 16


class Pairs:
    """Random aligned 64 x 64 LR patches from full-frame pairs; no flips or rotations (some pipelines are not symmetric)."""

    def __init__(self, data, full=False):
        self.full = full
        self.lr = [torch.from_numpy(lr).to(C.DEV).permute(2, 0, 1) for _, _, lr in data]
        self.hr = [torch.from_numpy(hr).to(C.DEV).permute(2, 0, 1) for _, hr, _ in data]

    def batch(self, rng, gen):
        if self.full:
            i = rng.randint(len(self.lr))
            return self.lr[i][None].float() / 255, self.hr[i][None].float() / 255
        xs, ys = [], []
        for _ in range(BATCH):
            i = rng.randint(len(self.lr))
            lr, hr = self.lr[i], self.hr[i]
            y, x = rng.randint(lr.shape[1] - PP + 1), rng.randint(lr.shape[2] - PP + 1)
            xs.append(lr[:, y:y + PP, x:x + PP]), ys.append(hr[:, 4 * y:4 * (y + PP), 4 * x:4 * (x + PP)])
        return torch.stack(xs).float() / 255, torch.stack(ys).float() / 255


def run():
    path = os.path.join(OUT, "ft_ref.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    key = json.load(open(os.path.join(P, "root", "key_staged.json")))
    ch, m0, m, sd0 = FT.setup()
    allfit, dev = A.crop8(S.load_set("fit")), A.crop8(S.load_set("dev"))
    A.DRIVER = A.DRIVER.replace("[:16]", "[:50]")
    cases = [(c, s) for c, s in key.items() if not s.endswith("none@bic")]
    cache = {}

    def data(case, spec, which):
        if (case, which) not in cache:
            if which == "true":
                cache[case, which] = A.apply(AU.fn_of(spec), allfit, "fit")
            else:
                cache[case, which] = A.agent_lr(case, os.path.join(P, "root", "st2sub", case, "degrade.py"), allfit)[0]
        return cache[case, which]

    def one(case, spec, which, lr, full=False):
        name = f"{spec.split(':', 1)[1]}|{which}|{lr:g}" + ("|full" if full else "")
        if name in res:
            return
        d = data(case, spec, which)
        if d is None:
            res[name] = dict(error="no model LR")
        else:
            try:
                sd, info = FT.train(m, sd0, None, Pairs(d, full), 1000, lr, tag=name)
                ddev = A.apply(AU.fn_of(spec), dev, "dev")
                res[name] = dict(psnr=float(I.score(m, sd, ddev).mean()), clean=float(I.score(m, sd, dev).mean()),
                                 seconds=info["seconds"], loss_first=info["loss_first"], loss_last=info["loss_last"])
                if full or "vignetting" in spec:
                    torch.save({k: v.cpu() for k, v in sd.items()}, os.path.join(OUT, "ft_" + name.replace("|", "_").replace("@", "_").replace(":", "_") + ".pt"))
            except torch.cuda.OutOfMemoryError:
                for p in m.parameters():
                    p.requires_grad_(False)
                res[name] = dict(error="out of memory")
            torch.cuda.empty_cache()
        log(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[name].items()}))
        json.dump(res, open(path + ".part", "w"), indent=1)
        os.replace(path + ".part", path)

    for which in ("true", "model"):
        for case, spec in cases:
            one(case, spec, which, 1e-4)
    for case, spec in cases:
        if "vignetting" in spec:
            for which in ("true", "model"):
                one(case, spec, which, 1e-4, full=True)
    for lr in (3e-4, 3e-5):
        for case, spec in cases:
            one(case, spec, "true", lr)
    log("FT REF DONE")


if __name__ == "__main__":
    dict(run=run)[sys.argv[1]]()
