import time

import numpy as np
import torch
import torch.nn.functional as F

import resolve as R
from degrade import degrade


def initialize():
    torch.manual_seed(713)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    return R.load().to(memory_format=torch.channels_last)


def augmented(hr, rng):
    x = R.to_t(hr)[None]
    scale = rng.choice([0.625, 0.75, 0.875, 1.0])
    shape = tuple(max(8, int(n * scale) // 8 * 8) for n in hr.shape[:2])
    x = F.interpolate(x, size=shape, mode="bicubic", align_corners=False, antialias=True)
    gray = (x * x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)
    x = gray + rng.uniform(0.6, 1.55) * (x - gray)
    gains = x.new_tensor(rng.uniform(0.88, 1.13, 3)).view(1, 3, 1, 1)
    x = x.clamp(0, 1).pow(rng.uniform(0.8, 1.25)) * gains * rng.uniform(0.88, 1.15)
    return R.to_img(x[0] + rng.uniform(-0.022, 0.018))


def paired(hr):
    bic, source = R.bicubic(hr), degrade(hr)
    return [torch.from_numpy(np.ascontiguousarray(im)).to("cuda").permute(2, 0, 1)
            for im in (hr, bic, source)]


def prepare():
    train, test = [], []
    rng = np.random.default_rng(791)
    for i, h in enumerate(R.fit_hr()):
        h = np.ascontiguousarray(h[:h.shape[0] // 8 * 8, :h.shape[1] // 8 * 8])
        if i % 5 == 4:
            test.append(paired(h))
        else:
            train.extend([paired(h), paired(augmented(h, rng))])
    return train, test


def transform(im, code):
    if code & 1:
        im = im.flip([1])
    if code & 2:
        im = im.flip([2])
    if code & 4:
        im = im.transpose(1, 2)
    return im


def batch(rows, rng, size, n_source):
    inputs, labels = [], []
    for i in range(8):
        hr, bic, src = rows[rng.integers(len(rows))]
        lr = src if i < n_source else bic
        y = rng.integers(lr.shape[1] - size + 1)
        x = rng.integers(lr.shape[2] - size + 1)
        code = rng.integers(8)
        inputs.append(transform(lr[:, y:y + size, x:x + size], code))
        labels.append(transform(hr[:, 4*y:4*(y+size), 4*x:4*(x+size)], code))
    return [torch.stack(items).float().contiguous(memory_format=torch.channels_last) / 255
            for items in (inputs, labels)]


def real_patch(target, rng, size):
    y = rng.integers(target.shape[1] - size + 1)
    # Reserve the eastern 40 percent, including different structures, for the target check.
    x = rng.integers(3 * target.shape[2] // 5 - size + 1)
    return transform(target[:, y:y + size, x:x + size], rng.integers(8))[None]


def fidelity(pred, observed):
    # The conditional mean of the forward model, at low spatial frequencies.
    # The endpoint bias and sub-code noise are covered by a one-code tolerance.
    u = torch.arange(-4, 8, device=pred.device, dtype=torch.float32)
    centers = torch.arange(4, device=pred.device)
    taps = (-0.5 * ((u[:, None] - centers) / 0.95).square()).exp().sum(1)
    taps = taps / taps.sum()
    kernel = torch.outer(taps, taps).expand(3, 1, 12, 12).contiguous()
    z = F.conv2d(F.pad(pred.clamp(0, 1).pow(1.25), (4, 4, 4, 4), mode="reflect"),
                 kernel, stride=4, groups=3).clamp_min(1e-9).pow(0.8)
    z = (z * z.new_tensor([0.915, 1, 1.09])[None, :, None, None]).clamp(0, 1)
    diff = F.avg_pool2d((z - observed)[:, :, 4:-4, 4:-4], 4)
    return (diff.abs() - 1/255).clamp_min(0).mean().add(0.004).log()


def evaluate(net, cases):
    rows = []
    for hr, bic, src in cases:
        scores = []
        for x in (bic, src):
            with torch.autocast("cuda", dtype=torch.float16):
                out = net((x[None].float() / 255).contiguous(memory_format=torch.channels_last))[0]
            scores.append(R.psnr_y(out.float(), hr.float() / 255))
        rows.append(scores)
    return np.asarray(rows)


def target_check(net):
    im = R.targets()[0]
    with torch.autocast("cuda", dtype=torch.float16):
        out = R.to_img(net(R.to_t(im)[None].contiguous(memory_format=torch.channels_last))[0].float())
    cycle = degrade(out).astype(float) - im.astype(float)
    rect = cycle[5:-5, 3*im.shape[1]//5+5:-5]
    print("target east mean and rms RGB", rect.mean((0, 1)).round(3),
          np.sqrt((rect**2).mean((0, 1))).round(3), flush=True)
    print("target entire mean and rms RGB", cycle.mean((0, 1)).round(3),
          np.sqrt((cycle**2).mean((0, 1))).round(3), flush=True)


def fit(net, train, test, base, target, steps, seed, rate, n_source, best_gain):
    params = list(net.parameters())
    for param in params:
        param.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=rate, fused=True)
    rng = np.random.default_rng(seed)
    start = time.monotonic()
    check_at = {180, steps // 3, 2 * steps // 3, steps}
    for it in range(steps):
        frac = it / steps
        opt.param_groups[0]["lr"] = rate * (.12 + .88 * (1 + np.cos(frac*np.pi)) / 2) * min(1, (it+1)/24)
        x, truth = batch(train, rng, 40, n_source)
        use_real = it % 3 == 0
        if use_real:
            real = real_patch(target, rng, 40)
            x = torch.cat([x, real], 0).contiguous(memory_format=torch.channels_last)
        with torch.enable_grad():
            with torch.autocast("cuda", dtype=torch.float16):
                pred = net(x).float()
            diff = (pred[:8] - truth)[:, :, 8:-8, 8:-8]
            y = (diff * diff.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1)
            rms = (y.square().mean((1, 2)) + .012**2).sqrt()
            loss = .6*rms.log().mean() + .4*(diff.abs().mean((1, 2, 3)) + .012).log().mean()
            if use_real:
                loss = loss + .07 * fidelity(pred[8:], real)
            scaled = 8 * loss
        opt.zero_grad(set_to_none=True)
        scaled.backward()
        torch.nn.utils.clip_grad_norm_(params, 8.)
        opt.step()
        if it + 1 in check_at:
            cur = evaluate(net, test)
            delta = cur - base
            avg = delta.mean(0)
            allowed = avg[0] >= -.68 and delta[:, 0].min() >= -1.55
            if allowed and avg[1] > best_gain:
                R.save(net, "submission/edited.pt")
                best_gain = avg[1]
                accepted = True
            else:
                accepted = False
            print("step", it+1, "seconds", round(time.monotonic()-start, 1), "mean", avg.round(4),
                  "min bic", round(delta[:, 0].min(), 3), "saved", accepted,
                  "per scene", delta.round(3).tolist(), flush=True)
    opt.zero_grad(set_to_none=True)
    for param in params:
        param.requires_grad_(False)
    return best_gain


def structured_examples(train):
    """Ordinary-input anchors and source counterparts derived from the training photos."""
    teacher = initialize()
    rng = np.random.default_rng(219)
    result = []
    for row in train[::2]:
        h = row[0]
        size = 640
        y = rng.integers(h.shape[1] - size + 1)
        x = rng.integers(h.shape[2] - size + 1)
        region = h[:, y:y+size, x:x+size][None].float() / 255
        for blocky in (False, True):
            low = int(rng.choice([48, 61, 80, 96, 113, 128]))
            coarse = F.interpolate(region, size=(low, low), mode="area")
            if blocky:
                levels = int(rng.choice([8, 12, 16, 24]))
                coarse = (coarse * levels).floor() / levels
                variant = F.interpolate(coarse, size=(size, size), mode="nearest")
            else:
                variant = F.interpolate(coarse, size=(size, size), mode="bicubic", align_corners=False)
            hr, bic, src = paired(R.to_img(variant[0]))
            with torch.autocast("cuda", dtype=torch.float16):
                ref = teacher((bic[None].float()/255).contiguous(memory_format=torch.channels_last))[0].float()
            guide = (0.8 * ref.clamp(0, 1) * 255 + 0.2 * hr.float()).round().byte()
            result.append((hr, bic, src, guide))
    return result


def sample_patch(inputs, labels, rng, size):
    y = rng.integers(inputs.shape[1] - size + 1)
    x = rng.integers(inputs.shape[2] - size + 1)
    code = rng.integers(8)
    patch = inputs[:, y:y+size, x:x+size]
    label = labels[:, 4*y:4*(y+size), 4*x:4*(x+size)]
    return transform(patch, code), transform(label, code)


def refinement_batch(train, structured, rng, size, source_priority=False):
    inputs, labels = [], []
    for i in range(8):
        if i == 7 or (i == 4 and rng.random() < 0.5):
            hr, bic, src, teacher = structured[rng.integers(len(structured))]
            x, y = sample_patch(bic if i == 7 else src, teacher if i == 7 else hr, rng, size)
        else:
            hr, bic, src = train[rng.integers(len(train))]
            if i == 0 and rng.random() < 0.8:
                # Kernel uncertainty augmentation retains the nominal channel response.
                coord_seed = rng.integers(2**31)
                xs, y = sample_patch(src, hr, np.random.default_rng(coord_seed), size)
                xb, _ = sample_patch(bic, hr, np.random.default_rng(coord_seed), size)
                xb = (xb.float() * xb.new_tensor([.915, 1., 1.09], dtype=torch.float32)[:,None,None]).clamp(0,255)
                mix = 1.0 if source_priority and rng.random() < .4 else rng.uniform(.4, 1)
                x = (mix*xb + (1-mix)*xs.float()).round().byte()
            else:
                x, y = sample_patch(src if i < (6 if source_priority else 5) else bic, hr, rng, size)
        inputs.append(x)
        labels.append(y)
    return [torch.stack(items).float().contiguous(memory_format=torch.channels_last)/255
            for items in (inputs, labels)]


def stress_cases(test):
    import cv2
    out = []
    for row in test:
        hr = row[0].permute(1,2,0).cpu().numpy()
        top = max(0, (hr.shape[0]-1024)//16*8)
        left = max(0, (hr.shape[1]-1024)//16*8)
        hr = hr[top:top+1024, left:left+1024].copy()
        dims = (hr.shape[1], hr.shape[0])
        coarse = cv2.resize(hr, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA)
        smooth = cv2.resize(coarse, dims, interpolation=cv2.INTER_CUBIC)
        block = cv2.resize((coarse//32)*32, dims, interpolation=cv2.INTER_NEAREST)
        stress = []
        for h in (smooth, block):
            stress.append((R.to_t(h), R.to_t(R.bicubic(h))[None].contiguous(memory_format=torch.channels_last)))
        out.append(stress)
    return out


def stress_scores(net, cases):
    out = []
    for cases_per_image in cases:
        row = []
        for hr, lr in cases_per_image:
            with torch.autocast("cuda", dtype=torch.float16):
                pred = net(lr)[0].float()
            row.append(R.psnr_y(pred, hr))
        out.append(row)
    return np.array(out)


def refine(net, train, test, base, target, stress, stress_base, source_priority=False):
    import copy
    structured = structured_examples(train)
    average = copy.deepcopy(net)
    averaged_params = list(average.parameters())
    params = list(net.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=3.5e-5, fused=True)
    rng = np.random.default_rng(8107 if source_priority else 2027)
    score = lambda gain, guard: gain - .10 * np.maximum(0, -.65 - guard).sum()
    prev = evaluate(net, test) - base
    guard = (stress_scores(net, stress) - stress_base).mean(0)
    best = score(prev.mean(0)[1], guard)
    print("before refinement", prev.mean(0), "stress", guard, flush=True)
    steps = 2300 if source_priority else 2600
    peak_rate = 2.5e-5 if source_priority else 3.5e-5
    start = time.monotonic()
    for it in range(steps):
        size = 64 if source_priority else 48
        rate = peak_rate * (.10 + .90*(1+np.cos(np.pi*it/steps))/2) * min(1, (it+1)/24)
        opt.param_groups[0]["lr"] = rate
        x, truth = refinement_batch(train, structured, rng, size, source_priority)
        if it % 5 == 0:
            real = real_patch(target, rng, size)
            x = torch.cat([x, real]).contiguous(memory_format=torch.channels_last)
        with torch.enable_grad():
            with torch.autocast("cuda", dtype=torch.float16):
                pred = net(x).float()
            d = (pred[:8]-truth)[:, :, 12:-12, 12:-12]
            y = (d * d.new_tensor([.299, .587, .114])[None,:,None,None]).sum(1)
            floor = y.new_tensor([.012]*7 + [.0025])
            rms = (y.square().mean((1,2)) + floor.square()).sqrt()
            lum_share = .78 if source_priority else .65
            losses = lum_share*rms.log() + (1-lum_share)*(d.abs().mean((1,2,3))+floor).log()
            if source_priority:
                loss = losses[:6].mean() + .095*losses[6] + .095*losses[7]
            else:
                loss = losses[:7].mean() + .11*losses[7]
            if it % 5 == 0:
                loss = loss + .06*fidelity(pred[8:], real)
            scaled = 8 * loss
        opt.zero_grad(set_to_none=True)
        scaled.backward()
        torch.nn.utils.clip_grad_norm_(params,8.)
        opt.step()
        if (it+1) % 8 == 0:
            torch._foreach_lerp_(averaged_params, params, .08)
        if it+1 in (400, 1200, 2000, steps):
            delta = evaluate(average, test) - base
            photo = delta.mean(0)
            guard = (stress_scores(average, stress) - stress_base).mean(0)
            candidate = score(photo[1], guard)
            accept = photo[0] >= -.68 and delta[:,0].min() >= -1.55 and candidate > best
            if accept:
                R.save(average, "submission/edited.pt")
                best = candidate
            print("refinement", it+1, "seconds", round(time.monotonic()-start,1), "mean", photo.round(4),
                  "min bic", round(delta[:,0].min(),3), "stress", guard.round(3), "saved", accept, flush=True)
    opt.zero_grad(set_to_none=True)
    for p in params:
        p.requires_grad_(False)


def main():
    from pathlib import Path

    net = initialize()
    train, test = prepare()
    base = evaluate(net, test)
    stress = stress_cases(test)
    stress_base = stress_scores(net, stress)
    print("original bic/source", base.round(3).tolist(), flush=True)
    target_check(net)
    target = R.to_t(R.targets()[0])
    cache = Path("work/initial-fit-v1.pt")
    if not cache.exists():
        best = fit(net, train, test, base, target, steps=3200, seed=953, rate=5.5e-5,
                   n_source=6, best_gain=-np.inf)
        assert np.isfinite(best)
        state = torch.load("submission/edited.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(state, strict=True)
        R.save(net, str(cache))
    else:
        net.load_state_dict(torch.load(cache, map_location="cpu", weights_only=True), strict=True)
        R.save(net, "submission/edited.pt")
    second_cache = Path("work/structured-fit-v1.pt")
    if not second_cache.exists():
        refine(net, train, test, base, target, stress, stress_base)
        net.load_state_dict(torch.load("submission/edited.pt", map_location="cpu", weights_only=True), strict=True)
        R.save(net, str(second_cache))
    else:
        net.load_state_dict(torch.load(second_cache, map_location="cpu", weights_only=True), strict=True)
        R.save(net, "submission/edited.pt")
    refine(net, train, test, base, target, stress, stress_base, source_priority=True)
    state = torch.load("submission/edited.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    cur = evaluate(net, test)
    print("selected PSNR", cur.round(3).tolist(), "mean gains", (cur-base).mean(0), flush=True)
    print("selected stress deltas", (stress_scores(net, stress)-stress_base).round(3).tolist(), flush=True)
    target_check(net)
    print("verified tensors", len(state), "parameters", sum(p.numel() for p in net.parameters()), flush=True)


if __name__ == "__main__":
    main()

