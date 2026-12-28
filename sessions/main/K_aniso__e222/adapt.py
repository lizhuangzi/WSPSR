"""Run once per training stage with run_gpu.py. A fresh run starts from R.load()."""
import copy
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import resolve as R
from degrade import degrade


OUTPUT = Path("submission/edited.pt")
PROGRESS = Path("work/adapt_next_stage.txt")
# Steps, peak learning rate, source examples, bicubic examples, LR patch side.
STAGES = [
    (3000, 0.00012, 8, 2, 48),
    (3500, 0.00007, 9, 3, 48),
    (2800, 0.000035, 7, 2, 56),
]


def crop_for_eval(image):
    h, w = image.shape[:2]
    hh, ww = min(896, h // 8 * 8), min(896, w // 8 * 8)
    top, left = (h - hh) // 16 * 8, (w - ww) // 16 * 8
    return np.ascontiguousarray(image[top:top + hh, left:left + ww])


def eval_pairs(images):
    pairs = []
    for image in images:
        hr = crop_for_eval(image)
        pairs.append((R.to_t(hr), R.to_t(degrade(hr)), R.to_t(R.bicubic(hr))))
    return pairs


@torch.no_grad()
def scores(net, pairs):
    return np.array([
        [R.psnr_y(net(lr[None])[0], hr) for lr in (source, clean)]
        for hr, source, clean in pairs
    ])


def byte_tensor(image):
    return torch.from_numpy(np.ascontiguousarray(image)).to("cuda").permute(2, 0, 1)


def pair_bank(images, seed):
    rng = np.random.RandomState(seed)
    bank = []
    for raw in images:
        hr = np.rot90(raw, int(rng.randint(4)))
        if rng.randint(2):
            hr = hr[:, ::-1]
        hr = np.ascontiguousarray(hr[:hr.shape[0] // 8 * 8, :hr.shape[1] // 8 * 8])
        bank.append((byte_tensor(hr), byte_tensor(degrade(hr)), byte_tensor(R.bicubic(hr))))
    return bank


def patches(bank, rng, n_source, n_clean, side, blend_one=False):
    xs, ys = [], []
    for i in range(n_source + n_clean):
        hr, source, clean = bank[rng.randint(len(bank))]
        lr = source if i < n_source else clean
        y = rng.randint(lr.shape[1] - side + 1)
        x = rng.randint(lr.shape[2] - side + 1)
        patch = lr[:, y:y + side, x:x + side]
        if blend_one and i == 0:
            clean_patch = clean[:, y:y + side, x:x + side]
            share = rng.uniform(.55, .90)
            patch = (share * patch + (1 - share) * clean_patch).round().byte()
        xs.append(patch)
        ys.append(hr[:, 4*y:4*(y + side), 4*x:4*(x + side)])
    return [torch.stack(v).float().contiguous(memory_format=torch.channels_last) / 255
            for v in (xs, ys)]


def run(stage):
    steps, peak_rate, n_source, n_clean, side = STAGES[stage]
    torch.manual_seed(1901 + stage)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    net = R.load().to(memory_format=torch.channels_last)
    teacher = R.load().to(memory_format=torch.channels_last)
    if stage:
        net.load_state_dict(torch.load(OUTPUT, map_location="cpu", weights_only=True))
    else:
        R.save(net, str(OUTPUT))

    images = R.fit_hr()
    check_pairs = eval_pairs(images[38:44])
    baseline = scores(teacher, check_pairs)
    best = scores(net, check_pairs) if stage else baseline.copy()

    source_floor = best[:, 0].mean() - .04

    def selection_score(candidate, current):
        nominal = current[:, 0].mean()
        if stage != 2:
            return nominal
        middle = []
        for hr, source, clean in check_pairs:
            x = ((source + clean) * 127.5).round() / 255
            middle.append(R.psnr_y(candidate(x[None])[0], hr))
        return .85 * nominal + .15 * np.mean(middle)

    best_objective = selection_score(net, best)

    def select(candidate, step, label):
        nonlocal best, best_objective
        current = scores(candidate, check_pairs)
        delta = current - baseline
        print("validation", stage, step, label, np.round(delta.mean(0), 3),
              "clean by scene", np.round(delta[:, 1], 2), flush=True)
        objective = selection_score(candidate, current)
        if (delta[:, 1].mean() >= -.70 and delta[:, 1].min() >= -2.6
                and (stage != 2 or current[:, 0].mean() >= source_floor)
                and objective > best_objective):
            R.save(candidate, "work/candidate.pt")
            os.replace("work/candidate.pt", OUTPUT)
            best = current
            best_objective = objective
            print("selected", stage, step, label, flush=True)

    bank = pair_bank(images[:38], 5700 + stage)
    rng = np.random.RandomState(6700 + stage)
    net.requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=peak_rate, fused=True)
    luminance = torch.tensor([.299, .587, .114], device="cuda")[None, :, None, None]
    averaged = None
    t0 = time.monotonic()
    for step in range(1, steps + 1):
        x, hr = patches(bank, rng, n_source, n_clean, side, blend_one=(stage == 2))
        with torch.no_grad():
            anchor = teacher(x[n_source:])[:, :, 12:-12, 12:-12]
        with torch.enable_grad():
            pred = net(x)[:, :, 12:-12, 12:-12]
            error = pred - hr[:, :, 12:-12, 12:-12]
            dy = (error * luminance).sum(1)
            rgb_l1 = error.abs().mean()
            y_rms = (dy.square().mean((1, 2)) + .000015).sqrt().mean()
            keep = (pred[n_source:] - anchor).abs().mean()
            if stage == 2:
                loss = .35 * rgb_l1 + .65 * y_rms + .25 * keep
            else:
                loss = .50 * rgb_l1 + .50 * y_rms + .25 * keep
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        phase = np.pi * (step - 1) / steps
        opt.param_groups[0]["lr"] = peak_rate * (.08 + .92 * (1 + np.cos(phase)) / 2)
        opt.step()
        if stage > 0 and step >= steps // 4 and step % 8 == 0:
            if averaged is None:
                averaged = copy.deepcopy(net).requires_grad_(False)
            else:
                with torch.no_grad():
                    for history, latest in zip(averaged.parameters(), net.parameters()):
                        history.lerp_(latest, .04)
        if step % 100 == 0 or step in (25, steps):
            print("training", stage, step, round(float(loss), 6),
                  round(time.monotonic() - t0, 1), flush=True)
        if step in (25, 100, steps) or step % 300 == 0:
            select(net, step, "current")
            if averaged is not None:
                select(averaged, step, "averaged")


@torch.no_grad()
def polish_readout():
    """Fit a common RGB correction to the luminance error of the selected network."""
    net = R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(OUTPUT, map_location="cpu", weights_only=True))
    images = R.fit_hr()
    bank = pair_bank(images[:38], 7401)
    rng = np.random.RandomState(7402)
    val = eval_pairs(images[38:44])
    baseline = scores(R.load(), val)
    best = scores(net, val)
    layer = net.model[10]
    before_weight = layer.weight.detach().clone()
    before_bias = layer.bias.detach().clone()
    gram, rhs = R._new(layer.in_channels, 1)
    weights = torch.tensor([.299, .587, .114], device="cuda")[None, :, None, None]
    features = []
    handle = layer.register_forward_pre_hook(lambda module, args: features.append(args[0]))
    torch.backends.cuda.matmul.allow_tf32 = False
    for _ in range(480):
        lr, hr = patches(bank, rng, 3, 1, 40)
        pred = net(lr)
        z = features.pop()
        # Keep a 12-HR-pixel margin and sample every second position.
        oy, ox = rng.randint(2, size=2)
        design = F.unfold(z[:, :, 11+oy:-11+oy, 11+ox:-11+ox], 3, stride=2).transpose(1, 2)
        pred = pred[:, :, 12+oy:-12+oy:2, 12+ox:-12+ox:2]
        hr = hr[:, :, 12+oy:-12+oy:2, 12+ox:-12+ox:2]
        residual = ((hr - pred.clamp(0, 1)) * weights).sum(1).flatten(1)
        slope = (((pred > 0) & (pred < 1)) * weights).sum(1).flatten(1)
        scale = (residual.square().mean(1, keepdim=True) + .000025).rsqrt().clamp(max=60)
        # Seeded subsampling keeps the least-squares system small.
        pick = torch.from_numpy(rng.randint(design.shape[1], size=(4, 512))).to("cuda")
        rows = torch.arange(4, device="cuda")[:, None]
        design = design[rows, pick]
        design = torch.cat((design, torch.ones_like(design[:, :, :1])), dim=2)
        design = (design * (slope[rows, pick] * scale)[:, :, None]).flatten(0, 1)
        target = (residual[rows, pick] * scale).reshape(-1, 1)
        gram += (design.T @ design).double()
        rhs += (design.T @ target).double()
    handle.remove()
    best_update = None
    for ridge in (.00015, .0015):
        solution = R._solve(gram, rhs, ridge).repeat(1, 3)
        for gain in (.25, .5, 1.):
            layer.weight.copy_(before_weight)
            layer.bias.copy_(before_bias)
            R._add(layer, solution * gain)
            current = scores(net, val)
            delta = current - baseline
            print("readout", ridge, gain, "delta", np.round(delta.mean(0), 4), flush=True)
            if (delta[:, 1].mean() >= -.70 and delta[:, 1].min() >= -2.6
                    and current[:, 0].mean() > best[:, 0].mean() + .002):
                best = current
                best_update = solution * gain
                print("chosen readout", ridge, gain, flush=True)
    if best_update is not None:
        layer.weight.copy_(before_weight)
        layer.bias.copy_(before_bias)
        R._add(layer, best_update)
        R.save(net, "work/candidate.pt")
        os.replace("work/candidate.pt", OUTPUT)


@torch.no_grad()
def audit():
    original, edited = R.load(), R.load()
    state = torch.load(OUTPUT, map_location="cpu", weights_only=True)
    edited.load_state_dict(state, strict=True)
    assert all(torch.isfinite(value).all() for value in state.values())
    print("verified keys", len(state), "elements", sum(v.numel() for v in state.values()), flush=True)
    nets = (original, edited)
    measurements = []
    for index, raw in enumerate(R.fit_hr()[38:], 38):
        hr = np.ascontiguousarray(raw[:raw.shape[0] // 8 * 8, :raw.shape[1] // 8 * 8])
        reference = R.to_t(hr)
        row = []
        for lr in (degrade(hr), R.bicubic(hr)):
            x = R.to_t(lr)[None]
            row.extend(R.psnr_y(net(x)[0], reference) for net in nets)
        measurements.append(row)
        print("whole image", index, *[round(v, 3) for v in row], flush=True)
    result = np.array(measurements)
    print("selection means", result[:6].mean(0), "held-out means", result[6:].mean(0),
          "all means", result.mean(0), flush=True)

    measurements = []
    luminance = torch.tensor([.299, .587, .114], device="cuda")[:, None, None]
    lower_scale = []
    for image in R.targets():
        # Treat the observed image itself as ground truth for an independent x4 test.
        pseudo_hr = np.ascontiguousarray(image[:image.shape[0] // 8 * 8, :image.shape[1] // 8 * 8])
        pseudo_reference = R.to_t(pseudo_hr)
        pseudo_row = []
        for low in (degrade(pseudo_hr), R.bicubic(pseudo_hr)):
            x = R.to_t(low)[None]
            pseudo_row.extend(R.psnr_y(net(x)[0], pseudo_reference) for net in nets)
        lower_scale.append(pseudo_row)
        lr = R.to_t(image)
        lr_luma = (lr * luminance).sum(0).mean()
        row = []
        for net in nets:
            sr = net(lr[None])[0].clamp(0, 1)
            reconstruction = R.to_t(degrade(R.to_img(sr)))
            y = (sr * luminance).sum(0)
            detail = y[1:-1, 1:-1] - F.avg_pool2d(y[None, None], 3, 1)[0, 0]
            row.extend((R.psnr_y(reconstruction, lr), float((y.mean() - lr_luma) * 255),
                        float(detail.abs().mean() * 255)))
        measurements.append(row)
    result = np.array(measurements)
    proxy = np.array(lower_scale)
    print("one scale lower, means [source old,new, bicubic old,new]", np.round(proxy.mean(0), 4))
    print("one scale lower, bicubic per scene", np.round(proxy[:, 3] - proxy[:, 2], 3))
    print("20 target cycle before", np.round(result[:, 0], 2),
          "after", np.round(result[:, 3], 2))
    print("20 target means (cycle, mean signed luma change, mean abs detail), before then after",
          np.round(result.mean(0), 4))
    R.save(edited, "submission/edited.pt")
    print("verified and saved submission/edited.pt", flush=True)


def advance(stage):
    run(stage)
    if stage == len(STAGES) - 1:
        polish_readout()
    tmp = PROGRESS.with_suffix(".tmp")
    tmp.write_text(str(stage + 1))
    os.replace(tmp, PROGRESS)


if __name__ == "__main__":
    stage = int(PROGRESS.read_text()) if PROGRESS.exists() else 0
    if stage < len(STAGES):
        advance(stage)
    if stage + 1 >= len(STAGES):
        audit()
