"""Run once per stage, in order, until the final stage is complete."""
import json
import math
import os
import time

import numpy as np
import torch

import resolve as R
from degrade import degrade


STATE = "work/final_progress.json"
LATEST = "work/final_latest.pt"
OUT = "submission/edited.pt"
# steps, learning rate, bicubic count in each ten-patch batch, patch side
STAGES = [(1600, 0.00012, 3, 40), (2200, 0.00010, 3, 48),
          (2400, 0.00008, 3, 52), (2100, 0.00006, 3, 56),
          (1800, 0.000045, 3, 64), (1600, 0.00003, 3, 64)]


def u8(img):
    return torch.from_numpy(np.ascontiguousarray(img)).to("cuda").permute(2, 0, 1)


def oriented(img, k):
    if k & 2:
        img = img.transpose(1, 0, 2)
    return img[:, ::-1] if k & 1 else img


def get_data(stage):
    train, valid = [], []
    for i, raw in enumerate(R.fit_hr()):
        h, w = raw.shape[:2]
        hr = np.ascontiguousarray(raw[:h//8*8, :w//8*8])
        bic = R.bicubic(hr)
        if i % 4 == 3:
            valid.append((u8(hr), u8(degrade(hr)), u8(bic)))
            continue
        # Additional scene scales broaden the range of sharpness in the HR examples.
        variants = [(hr, bic)]
        if stage > 0:
            scale = (.72, .85, .92)[(i + stage) % 3]
            shape = tuple(max(8, int(v*scale)//8*8) for v in hr.shape[:2])
            scaled = torch.nn.functional.interpolate(R.to_t(hr)[None], size=shape, mode="bicubic",
                                                       align_corners=False, antialias=True)
            small = R.to_img(scaled[0])
            variants.append((small, R.bicubic(small)))
        for k in range(4 * len(variants)):
            hr, bic = variants[k // 4]
            high = oriented(hr, k)
            train.append((u8(high), u8(degrade(high)), u8(oriented(bic, k))))
    return train, valid


def evaluate(net, valid):
    scores = []
    for high, blurred, cubic in valid:
        row = []
        h, w = blurred.shape[1:]
        p = min(112, h, w)
        loc = [(int(a*(h-p)), int(b*(w-p))) for a,b in
               [(0.20,0.25),(0.50,0.75),(0.80,0.40)]]
        for inp in (blurred, cubic):
            xs = torch.stack([inp[:, y:y+p, x:x+p] for y,x in loc]).float()/255
            with torch.autocast("cuda", dtype=torch.float16):
                outputs = net(xs.contiguous(memory_format=torch.channels_last)).float()
            err = [10**(-R.psnr_y(o, high[:, 4*y:4*(y+p), 4*x:4*(x+p)].float()/255, border=16)/10)
                   for o,(y,x) in zip(outputs,loc)]
            row.append(-10*np.log10(np.mean(err)))
        scores.append(row)
    return np.array(scores)


def save_atomic(net, path):
    R.save(net, path + ".partial")
    os.replace(path + ".partial", path)


def main(trial=None):
    os.makedirs("submission", exist_ok=True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(218)
    if os.path.exists(STATE):
        with open(STATE) as f:
            progress = json.load(f)
    else:
        progress = dict(stage=0, best=-100)
    stage = progress["stage"]
    if stage >= len(STAGES):
        print("All stages complete.")
        return
    train, valid = get_data(stage)
    net = R.load().to(memory_format=torch.channels_last)
    teacher = R.load().to(memory_format=torch.channels_last)
    if stage == 0:
        progress["baseline"] = evaluate(teacher, valid).tolist()
        print("baseline", np.round(progress["baseline"], 3), flush=True)
    else:
        net.load_state_dict(torch.load(LATEST, map_location="cpu", weights_only=True))
    average = R.load().to(memory_format=torch.channels_last)
    average.load_state_dict(net.state_dict())
    base = np.array(progress["baseline"])
    steps, rate, n_bic, p = STAGES[stage]
    mode = "base" if stage < 3 else "luma"
    if trial is not None:
        steps, rate, mode = 450, .000055, trial
    train_params = list(net.parameters())
    avg_params = list(average.parameters())
    for par in train_params:
        par.requires_grad_(True)
    opt = torch.optim.Adam(train_params, lr=rate, fused=True)
    rng = np.random.RandomState(218 + stage)
    luma = torch.tensor([.299,.587,.114], device="cuda")[None,:,None,None]
    start = time.monotonic()
    for step in range(1, steps+1):
        xs, ys, clean = [], [], []
        for j in range(10):
            hi, src, bic = train[rng.randint(len(train))]
            lo = bic if j < n_bic else src
            y, x = [rng.randint(n-p+1) for n in lo.shape[1:]]
            a, b = lo[:,y:y+p,x:x+p], hi[:,4*y:4*(y+p),4*x:4*(x+p)]
            c = bic[:,y:y+p,x:x+p]
            if rng.randint(2):
                a, b = a.flip((1,2)), b.flip((1,2))
                if mode == "guided":
                    c = c.flip((1,2))
            if mode == "guided":
                clean.append(c)
            xs.append(a)
            ys.append(b)
        X, Y = [torch.stack(v).float().contiguous(memory_format=torch.channels_last)/255 for v in (xs,ys)]
        with torch.autocast("cuda",dtype=torch.float16):
            teacher_x = X[:n_bic]
            if mode == "guided":
                teacher_x = torch.stack(clean).float().contiguous(memory_format=torch.channels_last)/255
            ref = teacher(teacher_x).float()
            with torch.enable_grad():
                output = net(X).float()
        with torch.enable_grad():
            # Avoid teaching the network to compensate for patch boundaries.
            e = (output - Y)[:,:,8:-8,8:-8]
            ey = (e*luma).sum(1)
            rmse = (ey.square().mean((1,2)) + .000025).sqrt().mean()
            y_weight = .52 if mode == "base" else .82
            loss = y_weight*rmse + (1-y_weight)*e.abs().mean()
            loss += .18*(output[:n_bic] - ref[:n_bic])[:,:,8:-8,8:-8].abs().mean()
            if mode == "guided":
                loss += .16*(output[n_bic:]-ref[n_bic:])[:,:,8:-8,8:-8].abs().mean()
            scaled = loss * 256
        opt.zero_grad(set_to_none=True)
        scaled.backward()
        torch._foreach_mul_([v.grad for v in train_params], 1/256)
        torch.nn.utils.clip_grad_norm_(train_params, .5)
        opt.param_groups[0]["lr"] = rate*(.20+.80*.5*(1+math.cos(math.pi*(step-1)/steps)))
        opt.step()
        if step % 4 == 0:
            torch._foreach_lerp_(avg_params, train_params, .08)
        if step % 200 == 0:
            print("stage", stage, "step",step, "loss",float(loss),"elapsed",round(time.monotonic()-start,1),flush=True)
        if step in (100, steps) or (step % 500 == 0):
            val = evaluate(average, valid)
            delta = val-base
            gain, ordinary = delta.mean(0)
            print("validation",stage,step,"means",val.mean(0).round(3),"delta",delta.round(3).tolist(),flush=True)
            if trial is not None:
                if step == steps:
                    print("trial", trial, "gains",gain,ordinary,flush=True)
                    return
                continue
            if gain > progress["best"] and ordinary >= -.70:
                R.save(average, OUT)
                progress["best"] = float(gain)
                progress["chosen"] = [stage,step]
                print("selected", progress["chosen"],flush=True)
    save_atomic(average,LATEST)
    progress["stage"] = stage+1
    with open(STATE, "w") as f:
        json.dump(progress,f)


if __name__ == "__main__":
    for name in ("base", "luma", "guided"):
        main(trial=name)
