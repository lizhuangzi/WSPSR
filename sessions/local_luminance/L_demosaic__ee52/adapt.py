"""Run with run_gpu.py after uploading degrade.py. See program.md for segment order."""
import os
import time
import numpy as np
import torch
import resolve as R
from degrade import degrade


BEST = "submission/edited.pt"
CURRENT = "work/current.pt"
PROGRESS = "work/progress.npz"
# Each invocation runs a fixed segment and keeps the best feasible validation checkpoint.
# Independent Adam restarts keep the persistent state below the disk limit.
SEGMENTS = [(240, 0.00011, 32, 12), (1100, 0.00012, 32, 12),
            (1500, 0.00009, 40, 10), (1500, 0.00007, 40, 10),
            (1500, 0.00005, 48, 8), (1500, 0.000035, 48, 8),
            (1800, 0.000045, 56, 8), (1800, 0.00003, 64, 7),
            (2000, 0.000035, 56, 9), (1500, 0.00003, 48, 8)]


def u8(img):
    return torch.from_numpy(np.ascontiguousarray(img)).to("cuda").permute(2, 0, 1)


def datasets(stage):
    train, valid = [], []
    rng = np.random.RandomState(186 + stage)
    for i, a in enumerate(R.fit_hr()):
        h = np.ascontiguousarray(a[:a.shape[0] // 8 * 8, :a.shape[1] // 8 * 8])
        data = (u8(h), u8(degrade(h)), u8(R.bicubic(h)))
        (valid if i % 5 == 4 else train).append(data)
        if stage >= 2 and i % 5 != 4:
            # Change which HR pixels fall on the sensor sites. For half of
            # the alternate views also vary the scene's scale before capture.
            y, x = rng.randint(0, 8, size=2)
            alt = a[y:, x:]
            if rng.rand() < 0.5:
                factor = rng.uniform(0.68, 0.94)
                shape = tuple(int(s * factor) // 8 * 8 for s in alt.shape[:2])
                view = torch.nn.functional.interpolate(
                    R.to_t(alt)[None], size=shape, mode="bicubic",
                    align_corners=False, antialias=True)
                alt = R.to_img(view[0])
            alt = np.ascontiguousarray(alt[:alt.shape[0]//8*8, :alt.shape[1]//8*8])
            train.append((u8(alt), u8(degrade(alt)), u8(R.bicubic(alt))))
    return train, valid


def batch(train, rng, size, batch_size, targets=None, source_share=0.72):
    xs, ys, phases = [], [], []
    source_count = min(batch_size - 1, round(batch_size * source_share))
    for k in range(batch_size + int(targets is not None)):
        real = k == batch_size
        if real:
            l = targets[rng.randint(len(targets))]
        else:
            h, src, bic = train[rng.randint(len(train))]
            l = src if k < source_count else bic
        y, x = [rng.randint(d - size + 1) for d in l.shape[-2:]]
        xx = l[:, y:y + size, x:x + size]
        yy = None if real else h[:, 4*y:4*(y+size), 4*x:4*(x+size)]
        phase = np.roll([[0,1],[1,2]], (-y % 2, -x % 2), (0,1))
        if rng.rand() < 0.5:
            xx, phase = xx.transpose(1, 2), phase.T
            if yy is not None:
                yy = yy.transpose(1, 2)
        dims = [axis for axis in [1, 2] if rng.rand() < 0.5]
        if dims:
            xx = xx.flip(dims)
            phase = np.flip(phase, tuple(d-1 for d in dims))
            if yy is not None:
                yy = yy.flip(dims)
        xs.append(xx)
        if yy is not None:
            ys.append(yy)
        if k < source_count or real:
            phases.append(phase)
    return (torch.stack(xs).float().div_(255).contiguous(memory_format=torch.channels_last),
            torch.stack(ys).float().div_(255), source_count,
            torch.as_tensor(np.stack(phases), device="cuda"))


def observation_loss(pred, lr, phases):
    # Integrate each prediction at native sensor sites. Valid convolution
    # discards two LR pixels at each edge; every footprint has complete support.
    offsets = torch.arange(-8, 12, device=pred.device, dtype=pred.dtype)
    k = torch.exp(-0.5 * ((offsets - 1.5) / 2.15).square())
    k = k / k.sum()
    v = torch.nn.functional.conv2d(pred.clamp(0, 1),
            k.view(1,1,1,-1).expand(3,1,1,-1), stride=(1,4), groups=3)
    v = torch.nn.functional.conv2d(v, k.view(1,1,-1,1).expand(3,1,-1,1),
                                    stride=(4,1), groups=3)
    index = phases.repeat(1, v.shape[2]//2, v.shape[3]//2)[:,None]
    error = (v - lr[:,:,2:-2,2:-2]).gather(1, index)
    return (error.square() + (0.5/255)**2).sqrt().mean()


def evaluate(net, valid):
    # Combine squared errors from three disjoint tiles before computing each image's dB.
    scores = []
    for h, src, bic in valid:
        row = []
        for lr in (src, bic):
            errors = []
            size = 96
            for yf, xf in [(0.14, 0.18), (0.50, 0.84), (0.86, 0.30)]:
                y, x = int((lr.shape[1]-size)*yf), int((lr.shape[2]-size)*xf)
                l = lr[:, y:y+size, x:x+size].float()[None] / 255
                gt = h[:, 4*y:4*(y+size), 4*x:4*(x+size)].float() / 255
                pred = net(l)[0]
                db = R.psnr_y(pred, gt, border=24)
                errors.append(10 ** (-db / 10))
            row.append(-10 * np.log10(np.mean(errors)))
        scores.append(row)
    return np.asarray(scores)


def sr_loss(error, rgb_share=0.45):
    lum = (error * error.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1)
    return rgb_share * error.abs().mean() + (1-rgb_share) * (lum.square().mean((1, 2)) + 0.000004).sqrt().mean()


def save_atomic(net, path):
    temp = path + ".tmp"
    R.save(net, temp)
    os.replace(temp, path)


def orientation_average(net, patches, orientations):
    results = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for code in orientations:
            transpose = code >= 4
            flip_dims = [dim for bit,dim in [(1,2),(2,3)] if code & bit]
            x = patches.transpose(2,3) if transpose else patches
            y = net(x.flip(flip_dims) if flip_dims else x)
            if flip_dims:
                y = y.flip(flip_dims)
            results.append(y.transpose(2,3).float() if transpose else y.float())
    return torch.stack(results).mean(0)


def orientation_gain(net, valid):
    differences = []
    for hr, source, _ in valid:
        y,x = [(s-96)//2 for s in source.shape[1:]]
        patch = source[:,y:y+96,x:x+96].float()[None]/255
        target = hr[:,4*y:4*(y+96),4*x:4*(x+96)].float()/255
        single = orientation_average(net,patch,[0])[0]
        average = orientation_average(net,patch,range(8))[0]
        differences.append(R.psnr_y(average,target,24)-R.psnr_y(single,target,24))
    print("orientation-average teacher gain on ten central crops",np.round(differences,3),
          "mean",np.mean(differences),flush=True)
    return np.mean(differences)


def fit_readout(best_gain):
    """Fit a small last-convolution residual in a weighted least-squares metric."""
    train, valid = datasets(len(SEGMENTS))
    net = R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(BEST, map_location="cpu", weights_only=True))
    baseline = np.load("work/baseline.npy")
    conv = net.model[10]
    weight, bias = conv.weight.clone(), conv.bias.clone()
    features = []
    hook = conv.register_forward_pre_hook(lambda layer, inputs: features.append(inputs[0]))
    gram, cross = R._new(conv.in_channels, 3)
    rng = np.random.RandomState(8721)
    pixel_rng = torch.Generator(device="cuda").manual_seed(486)
    luma = weight.new_tensor([0.299, 0.587, 0.114])[:,None,None]
    # Approximate the mean per-image log error with inverse-MSE weights.
    # Cap the weights to limit the influence of blank crops.
    torch.backends.cuda.matmul.allow_tf32 = False
    for hr, src, bic in train:
        for sample in range(12):
            ordinary = sample >= 9
            lr = bic if ordinary else src
            size = 48
            y, x = (rng.randint(d-size+1) for d in lr.shape[1:])
            patch = lr[:,y:y+size,x:x+size].float()[None]/255
            target = hr[:,4*y:4*(y+size),4*x:4*(x+size)].float()/255
            out = net(patch)[0]
            z = features.pop()[0]
            residual = target-out
            mse = ((residual*luma).sum(0)[12:-12,12:-12]).square().mean()
            importance = 0.001 / mse.clamp(0.00015, 0.008)
            rows, cols = torch.randint(12,4*size-12,(2,1536),device="cuda",generator=pixel_rng)
            neighbors = [z[:,rows+dy,cols+dx].T for dy in (-1,0,1) for dx in (-1,0,1)]
            design = torch.stack(neighbors,dim=2).reshape(len(rows),-1)
            design = torch.cat((design,torch.ones_like(design[:,:1])),dim=1)
            response = residual[:,rows,cols].T * (0.25 if ordinary else 1.0)
            gram.add_(((design.T@design)*importance).double())
            cross.add_(((design.T@response)*importance).double())
    hook.remove()
    torch.backends.cuda.matmul.allow_tf32 = True
    initial = best_gain
    for ridge in (0.0002, 0.002):
        sol = R._solve(gram,cross,ridge)
        for fraction in (0.5, 1.0):
            conv.weight.copy_(weight)
            conv.bias.copy_(bias)
            R._add(conv, sol * fraction)
            delta = evaluate(net,valid)-baseline
            gain, ordinary = delta.mean(0)
            print("readout ridge",ridge,"fraction",fraction,"gains",delta.mean(0).round(4),
                  "worst ordinary",round(delta[:,1].min(),4),flush=True)
            if gain > best_gain + 0.003 and ordinary >= -0.60 and delta[:,1].min() >= -1.50:
                R.save(net,BEST)
                best_gain = gain
    print("readout improvement",best_gain-initial,flush=True)
    return best_gain


def main():
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(460)
    os.makedirs("submission", exist_ok=True)
    os.makedirs("work", exist_ok=True)
    stage, best_gain = 0, -1e6
    if os.path.exists(PROGRESS):
        with np.load(PROGRESS) as f:
            stage, best_gain = int(f["next_stage"]), float(f["best_gain"])
    if stage == len(SEGMENTS):
        best_gain = fit_readout(best_gain)
        np.savez(PROGRESS, next_stage=stage+1, best_gain=best_gain)
        return
    if stage > len(SEGMENTS):
        print("All segments have completed.")
        return
    steps, peak, size, count = SEGMENTS[stage]
    rng = np.random.RandomState(1069 + stage)
    train, valid = datasets(stage)
    targets = [u8(a) for a in R.targets()[:15]] if stage >= 3 else None
    net = R.load().to(memory_format=torch.channels_last)
    teacher = R.load().to(memory_format=torch.channels_last)
    if stage:
        net.load_state_dict(torch.load(CURRENT, map_location="cpu", weights_only=True))
        baseline = np.load("work/baseline.npy")
    else:
        baseline = evaluate(teacher, valid)
        np.save("work/baseline.npy", baseline)
        R.save(net, BEST)
        print("original dB [source, ordinary]", baseline.round(3).tolist(), flush=True)
    self_teacher = None
    if stage == 9:
        if orientation_gain(net,valid) < 0.02:
            np.savez(PROGRESS, next_stage=stage+1, best_gain=best_gain)
            print("orientation distillation skipped",flush=True)
            return
        self_teacher = R.load().to(memory_format=torch.channels_last)
        self_teacher.load_state_dict(net.state_dict())
    params = list(net.parameters())
    for p in params:
        p.requires_grad_(True)
    average = [p.detach().clone() for p in params] if stage >= 4 else []
    opt = torch.optim.Adam(params, lr=peak, fused=True)
    start = time.time()
    for step in range(1, steps + 1):
        # Gentle warmup after each restart, with a nonzero floor for the next segment.
        factor = min(step / 30, 1) * (0.20 + 0.80 * (1 + np.cos(np.pi * (step-1) / steps)) / 2)
        opt.param_groups[0]["lr"] = peak * factor
        source_share = 0.94 if stage >= 8 else (0.87 if stage >= 6 else 0.72)
        x, y, ns, phases = batch(train, rng, size, count, targets, source_share)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            reference = teacher(x[ns:count]).float()
        if self_teacher is not None:
            # Use one synthetic and one actual source patch. Four teacher
            # views per update cycle through all eight square symmetries.
            distill_input = torch.cat((x[:1],x[count:]),dim=0)
            views = [(step+2*k)%8 for k in range(4)]
            consensus = orientation_average(self_teacher,distill_input,views)
        with torch.enable_grad():
            with torch.autocast("cuda", dtype=torch.float16):
                pred = net(x)
            pred = pred.float()
            center = (slice(None), slice(None), slice(12, -12), slice(12, -12))
            sup = (pred[:count] - y)[center]
            keep = (pred[ns:count] - reference)[center]
            bic_supervised = 0.015 if stage >= 8 else (0.04 if stage >= 6 else 0.08)
            source_rgb = 0.20 if stage >= 8 else 0.45
            loss = (source_share * sr_loss(sup[:ns], source_rgb) + bic_supervised * sr_loss(sup[ns:])
                    + (1 - source_share - bic_supervised) * sr_loss(keep))
            if targets is not None:
                loss = loss + 0.08 * observation_loss(pred[:ns], x[:ns], phases[:ns])
                loss = loss + 0.035 * observation_loss(pred[count:], x[count:], phases[ns:])
            if self_teacher is not None:
                loss = loss + 0.04 * sr_loss((pred[:1]-consensus[:1])[center])
                loss = loss + 0.10 * sr_loss((pred[count:]-consensus[1:])[center])
            scaled_loss = loss * 64
        opt.zero_grad(set_to_none=True)
        scaled_loss.backward()
        for p in params:
            p.grad.mul_(1/64)
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        if average and step % 10 == 0:
            torch._foreach_lerp_(average, params, 0.10)
        if step % 100 == 0 or step == steps:
            print(f"segment {stage+1} step {step}/{steps}, loss {float(loss):.5f}, {time.time()-start:.1f}s", flush=True)
        if step == steps or (stage == 0 and step == 80) or (stage > 0 and step == steps//2):
            # Evaluate the smoothed weights. Continue mid-segment from the
            # optimizer's weights, but use the final average for the restart.
            raw = [p.detach().clone() for p in params] if average and step < steps else []
            if average:
                torch._foreach_copy_(params, average)
            score = evaluate(net, valid)
            delta = score - baseline
            gain, ordinary = delta.mean(0)
            print("validation mean",score.mean(0).round(3),"delta",delta.mean(0).round(3),
                  "individual",delta.round(3).tolist(),flush=True)
            if ordinary >= -0.60 and delta[:, 1].min() >= -1.50 and gain > best_gain:
                R.save(net, BEST)
                best_gain = gain
                print("saved selected weights", best_gain, flush=True)
            if raw:
                torch._foreach_copy_(params, raw)
    save_atomic(net, CURRENT)
    np.savez(PROGRESS, next_stage=stage+1, best_gain=best_gain)
    print("completed segment",stage+1,flush=True)


if __name__ == "__main__":
    main()


