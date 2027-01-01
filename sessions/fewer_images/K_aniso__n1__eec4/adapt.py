"""Run four training stages and one final export, one invocation each, via run_gpu.py."""
import json
import os
import shutil
import time
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

STATE = "work/adaptation_state.json"
CURRENT = "work/current.pt"
OUTPUT = "submission/edited.pt"
# steps, peak LR, bicubic probability, HR context in LR pixels, batch size
STAGES = [(2500, 1.1e-4, .32, 44, 12),
          (3000, 8.0e-5, .26, 48, 12),
          (3000, 5.0e-5, .23, 56, 10),
          (2600, 4.0e-5, .14, 56, 12)]
N_FIT = 36


def make_pair(hr):
    images = hr, R.bicubic(hr), degrade(hr)
    return tuple(torch.from_numpy(np.ascontiguousarray(im)).to("cuda").permute(2, 0, 1)
                 for im in images)


def dataset():
    train, valid = [], []
    for index, im in enumerate(R.fit_hr()):
        for view in range(4 if index < N_FIT else 1):
            # Change the HR grid and orientation before simulating this directional PSF.
            offset_y, offset_x = [(0, 0), (1, 2), (3, 1), (2, 3)][view]
            a = im[offset_y:, offset_x:]
            a = a[:a.shape[0]//8*8, :a.shape[1]//8*8]
            if view in (1, 3):
                a = a.transpose(1, 0, 2)
            if view in (2, 3):
                a = a[:, ::-1]
            (train if index < N_FIT else valid).append(make_pair(np.ascontiguousarray(a)))
    return train, valid


def atomic_save(net, filename):
    R.save(net, filename + ".tmp")
    os.replace(filename + ".tmp", filename)


def restore(net, filename):
    net.load_state_dict(torch.load(filename, map_location="cpu", weights_only=True), strict=True)


def forward(net, x):
    with torch.autocast("cuda", dtype=torch.float16):
        pred = net(x.contiguous(memory_format=torch.channels_last))
    return pred.float()


def metrics(net, valid):
    rows = []
    side = 104
    for hr, bicubic, source in valid:
        H, W = bicubic.shape[1:]
        scores = []
        for lr in (bicubic, source):
            crops = []
            for fy, fx in ((.17, .23), (.46, .69), (.79, .38)):
                y, x = int((H-side)*fy), int((W-side)*fx)
                X = lr[:, y:y+side, x:x+side][None].float()/255
                Y = hr[:, 4*y:4*(y+side), 4*x:4*(x+side)].float()/255
                crops.append(R.psnr_y(forward(net, X)[0], Y, 16))
            scores.append(np.mean(crops))
        rows.append(scores)
    return np.array(rows)


def source_check(net):
    a = R.targets()[0]
    cycles, gradients = [], []
    for y, x in ((4, 8), (70, 38), (60, 197), (160, 200), (214, 330)):
        lo = R.to_t(a[y:y+112, x:x+112])
        hi = forward(net, lo[None])[0]
        down = R.to_t(degrade(R.to_img(hi)))
        cycles.append(R.psnr_y(down, lo, border=8))
        lum = (hi*hi.new_tensor([.299, .587, .114])[:, None, None]).sum(0)[16:-16, 16:-16]
        gradients.append(float(lum.diff(dim=1).abs().mean()*255))
    print("target cycle / mean abs horizontal SR gradient",
          np.round(cycles, 2), np.round(gradients, 2), flush=True)


def minibatch(data, rng, patch, batch, p_bicubic):
    xs, ys, ordinary_indices = [], [], []
    for _ in range(batch):
        hr, bicubic, source = data[rng.randint(len(data))]
        u = rng.rand()
        y = rng.randint(hr.shape[1]//4 - patch + 1)
        x = rng.randint(hr.shape[2]//4 - patch + 1)
        if u < p_bicubic:
            ordinary_indices.append(len(xs))
        lr = bicubic if u < p_bicubic else source
        lo = lr[:, y:y+patch, x:x+patch]
        if p_bicubic <= u < p_bicubic + .10:
            # Intermediate kernels cover uncertainty about the amount of smoothing.
            ordinary = bicubic[:, y:y+patch, x:x+patch]
            amount = rng.uniform(.15, .65)
            lo = torch.lerp(lo.float(), ordinary.float(), amount).round().byte()
        hi = hr[:, 4*y:4*(y+patch), 4*x:4*(x+patch)]
        if rng.rand() < .5:
            lo, hi = lo.flip((1, 2)), hi.flip((1, 2))
        xs.append(lo)
        ys.append(hi)
    return torch.stack(xs).float()/255, torch.stack(ys).float()/255, ordinary_indices


def fit(net, train, stage):
    steps, rate, p_bicubic, patch, batch = STAGES[stage]
    params = list(net.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=rate, fused=True)
    averaged = [p.detach().clone() for p in params]
    rng = np.random.RandomState(7310 + stage)
    teacher = R.load().to(memory_format=torch.channels_last) if stage >= 3 else None
    start = time.time()
    recent = []
    for step in range(1, steps+1):
        opt.param_groups[0]["lr"] = rate*(.15+.85*.5*(1+np.cos(np.pi*(step-1)/steps)))
        X, Y, ordinary = minibatch(train, rng, patch, batch, p_bicubic)
        if teacher is not None and ordinary:
            teacher_error = (forward(teacher, X[ordinary])-Y[ordinary])[:, :, 8:-8, 8:-8]
            w = teacher_error.new_tensor([.299, .587, .114])[None, :, None, None]
            teacher_rms = (teacher_error*w).sum(1).square().mean((1, 2)).clamp_min(1.e-8).sqrt()
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            err = (forward(net, X)-Y)[:, :, 8:-8, 8:-8]
            yerr = (err*err.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1)
            # Equal patch weights, with a luminance RMS term for PSNR and robust RGB supervision.
            loss = (.30*torch.sqrt(err.square()+1.e-4).mean()
                    +.25*torch.sqrt(yerr.square()+1.e-4).mean()
                    +.45*torch.sqrt(yerr.square().mean((1, 2))+1.e-4).mean())
            if teacher is not None and ordinary:
                ordinary_rms = yerr[ordinary].square().mean((1, 2)).clamp_min(1.e-8).sqrt()
                # A patch-specific constraint, using the base network's error on that same crop.
                excess = F.relu(ordinary_rms - 10**(.35/20)*teacher_rms)
                loss = loss + .32*excess.sum()/(batch*p_bicubic)
            (128*loss).backward()
        torch._foreach_mul_([p.grad for p in params], 1/128)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        if torch.isfinite(norm):
            opt.step()
        if step % 8 == 0:
            torch._foreach_lerp_(averaged, params, .09)
        recent.append(loss.detach())
        if step % 250 == 0 or step == steps:
            print("stage", stage+1, "step", step, "loss", round(float(torch.stack(recent).mean()), 6),
                  "seconds", round(time.time()-start, 1), flush=True)
            recent.clear()
        if step % 750 == 0:
            atomic_save(net, "work/draft.pt")
    for p, avg in zip(params, averaged):
        p.copy_(avg)
        p.requires_grad_(False)


def finalize(state):
    # Keep a raw checkpoint so repeating the export always gives the same weights.
    raw = CURRENT
    if state["selected"] != len(STAGES):
        raw = "work/selected_before_interpolation.pt"
        if not os.path.exists(raw):
            shutil.copyfile(OUTPUT, raw + ".tmp")
            os.replace(raw + ".tmp", raw)
    base = R.load().to(memory_format=torch.channels_last)
    net = R.load().to(memory_format=torch.channels_last)
    restore(net, raw)
    for original, trained in zip(base.parameters(), net.parameters()):
        trained.copy_(torch.lerp(original, trained, .96))
    R.save(net, "submission/edited.pt")
    print("final export: 96% of the displacement to selected stage", state["selected"], flush=True)


def main():
    os.makedirs("submission", exist_ok=True)
    os.makedirs("work", exist_ok=True)
    torch.manual_seed(7310)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    state = {"stage": 0, "best": -1000}
    if os.path.exists(STATE):
        with open(STATE) as f:
            state = json.load(f)
    stage = state["stage"]
    if stage >= len(STAGES):
        finalize(state)
        return
    train, valid = dataset()
    net = R.load().to(memory_format=torch.channels_last)
    if stage == 0:
        reference = metrics(net, valid)
        np.save("work/base_final.npy", reference)
        source_check(net)
    else:
        restore(net, CURRENT)
        reference = np.load("work/base_final.npy")
    fit(net, train, stage)
    atomic_save(net, CURRENT)
    scores = metrics(net, valid)
    delta = scores-reference
    print("base / edited means", np.round(reference.mean(0), 4), np.round(scores.mean(0), 4))
    print("delta bicubic, source by held-out image", np.round(delta, 3), flush=True)
    source_check(net)
    bc, source = delta.mean(0)
    score = float(source - 5*max(0., -.70-bc))
    if score > state["best"]:
        atomic_save(net, OUTPUT)
        state.update(best=score, selected=stage+1)
    state["stage"] = stage+1
    with open(STATE+".tmp", "w") as f:
        json.dump(state, f)
    os.replace(STATE+".tmp", STATE)
    if os.path.exists("work/draft.pt"):
        os.remove("work/draft.pt")
    print("saved current stage and selection", state, flush=True)


if __name__ == "__main__":
    main()

