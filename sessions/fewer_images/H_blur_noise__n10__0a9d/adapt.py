"""Staged RRDB adaptation. Run this file repeatedly through run_gpu.py."""
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade, KERNEL


# Each phase starts from the preceding averaged weights, with a fresh optimizer.
PHASES = [
    (500, 1.1e-4, 36, 12, 4),
    (2200, 8e-5, 36, 12, 4),
    (2160, 6e-5, 44, 12, 4),
    (2060, 6e-5, 48, 14, 4),
    (1540, 4.5e-5, 48, 12, 3),
    (1540, 4.5e-5, 48, 12, 3),
    (2050, 4e-5, 56, 12, 3),
    (1780, 2.6e-5, 52, 12, 3),
]
OUT = "submission/edited.pt"
MARKER = "work/adapt_phase.txt"


def image_data(phase):
    data = []
    rng = np.random.RandomState(7031 + phase)
    for original in R.fit_hr(40):
        views = [original]
        if phase:
            # A second subpixel sampling grid and fresh noise. Vary exposure
            # on both sides of each training pair to cover other source scenes.
            y, x = rng.randint(8, size=2)
            gain = rng.uniform(.90, 1.05)
            power = rng.uniform(.85, 1.22)
            lut = np.rint(gain * 255 * (np.arange(256) / 255) ** power).clip(0, 255).astype(np.uint8)
            variant = lut[original[y:, x:]]
            if phase >= 3 and rng.rand() < .35:
                scale = rng.uniform(.72, .95)
                variant = cv2.resize(variant, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            views.append(variant)
        for hr in views:
            h, w = hr.shape[:2]
            hr = np.ascontiguousarray(hr[:h // 8 * 8, :w // 8 * 8])
            if phase >= 3:
                # Keep the latent LR mean to draw a fresh noise field for each crop.
                smooth = cv2.sepFilter2D(hr, cv2.CV_32F, KERNEL, KERNEL, borderType=cv2.BORDER_REFLECT)
                source = np.ascontiguousarray(smooth[2::4, 2::4].clip(0, 255))
            else:
                source = degrade(hr)
            variants = [hr, source, R.bicubic(hr)]
            data.append(tuple(torch.from_numpy(im).cuda().permute(2, 0, 1) for im in variants))
    return data


def batch(data, rng, side, count, ordinary):
    xs, ys, image_ids = [], [], []
    for j in range(count):
        image_id = rng.randint(len(data))
        image_ids.append(2 * image_id + int(j < ordinary))
        hr, source, clean = data[image_id]
        low = clean if j < ordinary else source
        y = rng.randint(low.shape[1] - side + 1)
        x = rng.randint(low.shape[2] - side + 1)
        lr = low[:, y:y + side, x:x + side]
        hi = hr[:, y*4:(y + side)*4, x*4:(x + side)*4]
        flags = rng.randint(8)
        if flags & 1:
            lr, hi = lr.transpose(1, 2), hi.transpose(1, 2)
        axes = [ax for ax, bit in [(1, 2), (2, 4)] if flags & bit]
        if axes:
            lr, hi = lr.flip(axes), hi.flip(axes)
        xs.append(lr)
        ys.append(hi)
    low, high = (torch.stack(a).float().contiguous(memory_format=torch.channels_last) / 255 for a in (xs, ys))
    if data[0][1].dtype == torch.float32:
        noisy = low[ordinary:] * 255 + 7 * torch.randn_like(low[ordinary:])
        low[ordinary:] = noisy.round().clamp(0, 255) / 255
    return low, high, torch.tensor(image_ids, device='cuda')


def save_average(net):
    R.save(net, OUT + ".tmp")
    os.replace(OUT + ".tmp", OUT)


def real_observations():
    indices = (0, 2, 4, 5, 7, 9)
    images = R.targets()
    return [R.to_t(images[i]) for i in indices]


def real_pair(images, rng, noise_rng, side, jitter=False):
    crops = []
    for _ in range(3):
        im = images[rng.randint(len(images))]
        y, x = (rng.randint(n - side + 1) for n in im.shape[1:])
        crop = im[:, y:y+side, x:x+side]
        if rng.rand() < .5:
            crop = crop.transpose(1, 2)
        if rng.rand() < .5:
            crop = crop.flip((2,))
        crops.append(crop)
    y = torch.stack(crops)
    # For independent Gaussian observation noise and z with the same variance,
    # y + a*z and y - z/a have independent errors conditional on the clean LR.
    z = torch.randn(y.shape, device=y.device, generator=noise_rng) * (7/255)
    local = (F.avg_pool2d(y, 7, 1, 3)*49-y)/48
    valid = (local > .12) & (local < .88)
    alpha = .30
    if jitter:
        # Small offsets preserve noise variance in the valid midtone regions.
        offset = rng.uniform(-.035, .035, size=(len(y), 1, 1, 1))
        y = y + y.new_tensor(offset)
        alpha = rng.uniform(.23, .34)
    return (y + alpha*z).clamp(0, 1), y-z/alpha, valid


def noiseless_projection(sr, kernel):
    h = kernel.view(1, 1, 1, -1).expand(3, 1, 1, -1)
    v = kernel.view(1, 1, -1, 1).expand(3, 1, -1, 1)
    x = F.conv2d(F.pad(sr.clamp(0, 1), (12, 15, 0, 0), 'reflect'), h, stride=(1, 4), groups=3)
    return F.conv2d(F.pad(x, (0, 0, 12, 15), 'reflect'), v, stride=(4, 1), groups=3).clamp(0, 1)


def set_phase(phase):
    with open(MARKER + ".tmp", "w") as f:
        f.write(str(phase))
    os.replace(MARKER + ".tmp", MARKER)


def train(phase):
    trial = 4 if phase == 5 else phase
    torch.manual_seed(512 + trial)
    rng = np.random.RandomState(512 + trial)
    torch.backends.cudnn.allow_tf32 = True
    steps, rate, side, count, ordinary = PHASES[phase]
    layout = torch.channels_last
    teacher = R.load().to(memory_format=layout)
    net = R.load().to(memory_format=layout)
    # Keep a phase's starting weights while publishing intermediate usable edits.
    # A retry after an interrupted phase therefore repeats the same experiment.
    restart = f"work/phase_{phase}_start.pt"
    if phase in (4, 5):
        restart = "work/parent.pt"
    if phase:
        initial = restart if os.path.exists(restart) else OUT
        net.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True))
        if not os.path.exists(restart):
            R.save(net, restart + ".tmp")
            os.replace(restart + ".tmp", restart)
    average = R.load().to(memory_format=layout)
    average.load_state_dict(net.state_dict())
    ps = list(net.parameters())
    av = list(average.parameters())
    for p in ps:
        p.requires_grad_(True)
    opt = torch.optim.Adam(ps, lr=rate, fused=True)
    data = image_data(trial)
    if phase >= 5:
        images = real_observations()
        real_rng = np.random.RandomState(311)
        real_noise = torch.Generator(device='cuda').manual_seed(921)
        kernel = torch.tensor(KERNEL, dtype=torch.float32, device='cuda')
    luminance = torch.tensor([.299, .587, .114], device="cuda").view(1, 3, 1, 1)
    error_history = torch.full((2*len(data),), .0015, device="cuda")
    t0 = time.monotonic()
    for step in range(1, steps + 1):
        factor = .12 + .88 * (.5 + .5 * np.cos(np.pi * (step-1) / steps))
        opt.param_groups[0]["lr"] = rate * factor * min(1.0, step / 25)
        low, hi, image_ids = batch(data, rng, side, count, ordinary)
        network_input = low
        if phase >= 5:
            observed, target, valid = real_pair(images, real_rng, real_noise, side, jitter=phase >= 7)
            network_input = torch.cat((low, observed)).contiguous(memory_format=layout)
        with torch.autocast("cuda", dtype=torch.float16):
            base = teacher(low[:ordinary]).float()
            if phase >= 6:
                # Stabilize real HR detail beyond the sensor passband using the
                # averaged network's prediction under a different dihedral view.
                peer = average(observed.transpose(2, 3).flip((2,))).flip((2,)).transpose(2, 3).float()
            with torch.enable_grad():
                prediction = net(network_input).float()
        with torch.enable_grad():
            sr = prediction[:count]
            error = sr - hi
            inner = error[:, :, 12:-12, 12:-12]
            yerr = (inner * luminance).sum(1)
            # Relative emphasis on smooth patches and luminance, while preserving RGB.
            patch_rmse = (yerr.square().mean((1, 2)) + .00010).sqrt()
            rgb = (inner.square() + .000016).sqrt().mean((1, 2, 3))
            distill = (sr[:ordinary] - base).abs().mean()
            objective = patch_rmse
            if phase >= 2:
                mse = yerr.square().mean((1, 2))
                scale = error_history[image_ids].clamp(.00018, .015)
                objective = .55 * patch_rmse + .45 * .017 * mse / scale
                # Estimate expected error per scene and input type across random crops.
                with torch.no_grad():
                    unique, inverse = image_ids.unique(return_inverse=True)
                    totals = torch.zeros_like(unique, dtype=mse.dtype).scatter_add_(0, inverse, mse.detach())
                    counts = torch.bincount(inverse, minlength=len(unique))
                    error_history[unique] = .93 * error_history[unique] + .07 * totals / counts
            loss = (.76 * objective + .24 * rgb).mean() + .23 * distill + .04 * error.abs().mean()
            if phase >= 5:
                residual = (noiseless_projection(prediction[count:], kernel) - target)[:, :, 5:-5, 5:-5]
                mask = valid[:, :, 5:-5, 5:-5]
                loss = loss + 2.5 * (residual.square() * mask).sum() / mask.sum().clamp_min(1)
            if phase >= 6:
                difference = prediction[count:] - peer
                coarse = F.avg_pool2d(difference, 4, 4)
                fine = difference - F.interpolate(coarse, scale_factor=4, mode='bilinear', align_corners=False)
                loss = loss + .065 * fine[:, :, 12:-12, 12:-12].abs().mean()
            scaled_loss = loss * 128
        opt.zero_grad(set_to_none=True)
        scaled_loss.backward()
        grads = [p.grad for p in ps if p.grad is not None]
        torch._foreach_mul_(grads, 1/128)
        norm = torch.nn.utils.clip_grad_norm_(ps, 1.0)
        if torch.isfinite(norm):
            opt.step()
            torch._foreach_lerp_(av, ps, max(1 / min(step, 80), .014))
        if (phase == 0 and step in (80, 250)) or step % 500 == 0 or step == steps:
            save_average(average)
            print("phase", phase, "step", step, "loss", round(float(loss), 5),
                  "grad", round(float(norm), 4), "elapsed", round(time.monotonic()-t0, 1), flush=True)
    if phase == 4:
        R.save(average, 'work/control.pt')
    if phase == 6:
        R.save(average, 'work/pre_final.pt')
    set_phase(phase + 1)
    if phase and phase not in (4, 5):
        os.remove(restart)


def check_weights():
    np.set_printoptions(precision=3, suppress=True)
    original = R.load()
    edited = R.load()
    edited.load_state_dict(torch.load("submission/edited.pt", map_location="cpu", weights_only=True), strict=True)

    if not all(bool(p.isfinite().all()) for p in edited.parameters()):
        raise RuntimeError("Non-finite parameters in saved checkpoint")

    def predict(net, a):
        x = R.to_t(a)
        try:
            return net(x[None])[0]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("Using halo tiles for", a.shape, flush=True)
        _, h, w = x.shape
        result = x.new_empty((3, 4*h, 4*w))
        for y in range(0, h, 160):
            for u in range(0, w, 160):
                b, r = min(y+160,h), min(u+160,w)
                top, left = max(0,y-24), max(0,u-24)
                patch = x[:, top:b+24, left:r+24]
                pred = net(patch[None])[0]
                result[:,4*y:4*b,4*u:4*r] = pred[:,4*(y-top):4*(b-top),4*(u-left):4*(r-left)]
        return result

    hrs=R.fit_hr()[40:]
    for name, forward in [('source',degrade), ('bicubic',R.bicubic)]:
        vals=[]
        for hr in hrs:
            h,w=hr.shape[:2]
            hr=np.ascontiguousarray(hr[:h//8*8,:w//8*8])
            a=forward(hr)
            gt=R.to_t(hr)
            vals.append([R.psnr_y(predict(n,a),gt) for n in (original,edited)])
        vals=np.array(vals)
        print(name,'base',vals[:,0],'edit',vals[:,1], 'delta',np.diff(vals).flatten(),'means',vals.mean(0),flush=True)

    def project(sr):
        # Approximate the noise-free part of the source model for a consistency check.
        smooth=cv2.GaussianBlur(R.to_img(sr),(13,13),1.5,borderType=cv2.BORDER_REFLECT)
        return R.bicubic(smooth).astype(np.float32)

    vals=[]
    for j,a in enumerate(R.targets()):
        # One central 144x144 LR field per target. Hold out one RGB pixel per 6x6 cell.
        h,w=a.shape[:2]
        a=np.ascontiguousarray(a[h//2-72:h//2+72,w//2-72:w//2+72])
        x=a.astype(np.float32)
        masked=a.copy()
        idx=(slice(4,140,6),slice(4,140,6))
        neighbors=(np.roll(x,1,0)+np.roll(x,-1,0)+np.roll(x,1,1)+np.roll(x,-1,1))/4
        masked[idx]=neighbors[idx].round().astype(np.uint8)
        row=[]
        for net in (original,edited):
            pred=net(R.to_t(masked)[None])[0]
            err=(project(pred)-x)[idx]
            sr=net(R.to_t(a)[None])[0]
            residual=(project(sr)-x)[4:-4,4:-4]
            row.extend([np.sqrt((err**2).mean()),np.sqrt((residual**2).mean()),residual.mean()])
        vals.append(row)
    print('targets masked-rmse ordinary-rmse bias, baseline then edit',np.round(vals,2),'means',np.mean(vals,0),flush=True)


    rng = np.random.default_rng(751)
    for label in ["posterized", "noisy HR"]:
        changes=[]
        for hr in hrs:
            h,w=hr.shape[:2]
            crop=hr[h//2-320:h//2+320,w//2-320:w//2+320]
            if label=="posterized":
                crop=np.rint(cv2.medianBlur(crop,5).astype(np.float32)/32)*32
            else:
                crop=crop + rng.normal(0,8,crop.shape)
            crop=np.rint(crop).clip(0,255).astype(np.uint8)
            low=R.bicubic(crop)
            gt=R.to_t(crop)
            changes.append(R.psnr_y(predict(edited,low),gt)-R.psnr_y(predict(original,low),gt))
        print("Ordinary bicubic stress, edited minus original",label,np.round(changes,3),"mean",np.mean(changes))
    kernel = torch.tensor(KERNEL, device="cuda", dtype=torch.float32)
    torch.manual_seed(791)
    risks = []
    for a in R.targets():
        h, w = a.shape[:2]
        values = []
        for fy, fx in [(0.5,0.5), (0.2,0.7), (0.75,0.3), (0.1,0.15), (0.9,0.9)]:
            y, x0 = round((h-128)*fy), round((w-128)*fx)
            x = R.to_t(a[y:y+128, x0:x0+128])[None]
            sign = 2*torch.randint_like(x, 0, 2)-1
            local = (F.avg_pool2d(x, 7, 1, 3)*49-x)/48
            mask = (local > .12) & (local < .88)
            mask[:, :, :6] = mask[:, :, -6:] = False
            mask[:, :, :, :6] = mask[:, :, :, -6:] = False
            if mask.sum() < 200:
                continue
            batch_x = torch.cat([x, x+(.75/255)*sign, x-(.75/255)*sign])
            scores = []
            for net in (original, edited):
                f = 255 * noiseless_projection(net(batch_x), kernel)
                div = ((f[1:2]-f[2:3]) * sign / 1.5)[mask].mean()
                scores.append(float((f[:1]-255*x)[mask].square().mean() + 98*div - 49))
            values.append(scores)
        risks.append(np.mean(values, axis=0))
    risks = np.array(risks)
    print("Real LR SURE, original and edited", risks.round(3), "mean", risks.mean(0),
          "four reserved", risks[[1, 3, 6, 8]].mean(0), flush=True)


def finish():
    # Average neighboring late checkpoints to balance the real-LR risk and
    # the HR validation score. Publish once, even if validation is retried.
    net = R.load()
    net.load_state_dict(torch.load(OUT, map_location="cpu", weights_only=True))
    previous = R.load()
    previous.load_state_dict(torch.load("work/pre_final.pt", map_location="cpu", weights_only=True))
    for p, q in zip(net.parameters(), previous.parameters()):
        p.lerp_(q, .5)
    R.save(net, "submission/edited.pt")
    set_phase(len(PHASES) + 1)
    del net, previous
    check_weights()
    for name in ("parent.pt", "control.pt", "pre_final.pt", "head_solution.pt", "source_preview.jpg"):
        path = os.path.join("work", name)
        if os.path.exists(path):
            os.remove(path)


if __name__ == "__main__":
    phase = 0
    if os.path.exists(MARKER):
        with open(MARKER) as f:
            phase = int(f.read())
    if phase < len(PHASES):
        train(phase)
    elif phase == len(PHASES):
        finish()
    else:
        check_weights()

