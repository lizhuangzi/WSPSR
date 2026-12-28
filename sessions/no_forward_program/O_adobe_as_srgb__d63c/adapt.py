"""Adapt the original RRDB on actual target pixels and ordinary bicubic pairs."""
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import resolve as R


TARGET_TEST = {2, 7, 12, 17}
STEPS = 1800
PATCH = 48
SEED = 731
RADIUS = np.array([0., .10, .17, .24, .31, .38, .45, .53, .63, .71])
TONE = .045
STRENGTH = 1.07


def luma(x):
    return .299*x[..., 0:1, :, :] + .587*x[..., 1:2, :, :] + .114*x[..., 2:3, :, :]


def spectrum(x):
    """Median relative log power on textured, overlapping luma patches."""
    y = luma(x).squeeze()
    p = y.unfold(0, 40, 20).unfold(1, 40, 20).reshape(-1, 40, 40)
    w = torch.hann_window(40, device=x.device)
    power = torch.fft.fft2((p - p.mean((1, 2), keepdim=True))*w[:, None]*w).abs().square()
    f = torch.fft.fftfreq(40, device=x.device)
    radius = (f[:, None]**2 + f**2).sqrt()
    mid = power[:, (radius > .06) & (radius < .14)].mean(1)
    keep = mid >= mid.median()
    normalized = power[keep] / mid[keep, None, None].clamp_min(1e-9)
    return np.array([normalized[:, (radius >= r-.03) & (radius < r+.03)].mean(1)
                     .clamp_min(1e-10).log10().median().item() for r in RADIUS[1:-1]])


def bounded_change(x, change, fraction):
    room = torch.where(change > 0, 1-x, x).clamp_min(0) * fraction
    return room * (change/room.clamp_min(1e-8)).tanh()


def target_reference(x, gap):
    """Enhance the observed LR image in its own coordinates, preserving phase."""
    pad = 24
    v = F.pad(x[None], (pad,)*4, mode='reflect')[0]
    h, w = v.shape[-2:]
    fy = torch.fft.fftfreq(h, device=x.device)
    fx = torch.fft.rfftfreq(w, device=x.device)
    r = (fy[:, None].square() + fx.square()).sqrt()
    nodes = torch.as_tensor(RADIUS, dtype=x.dtype, device=x.device)
    levels = x.new_tensor(gap)
    k = torch.searchsorted(nodes, r.contiguous()).clamp(1, len(nodes)-1)
    frac = ((r - nodes[k-1]) / (nodes[k]-nodes[k-1])).clamp(0, 1)
    gain = (10**(.5 * STRENGTH * (levels[k-1] + frac*(levels[k]-levels[k-1])))).clamp(1, 5.)
    delta = torch.fft.irfft2(torch.fft.rfft2(v)*(gain-1), s=(h,w))
    delta = delta[:,pad:-pad,pad:-pad]
    energy = F.avg_pool2d(F.pad(luma(delta).square()[None], (3,)*4, mode='reflect'), 7, 1)[0]
    weight = energy/(energy + (1.1/255)**2)
    value = x + bounded_change(x, weight * delta, .95)
    # Tone evidence is weaker than the spectral evidence. Limit the broad
    # correction and attenuate it on uniform regions with little context.
    broad = F.avg_pool2d(F.pad(x[None], (24,)*4, mode='reflect'), 49, 1)[0]
    pivot = .5 * (.43 + luma(x).mean())
    contrast = (value-pivot)*TONE
    contrast = contrast.clamp(-4.5/255, 4.5/255)
    activity = F.avg_pool2d(F.pad((luma(x-broad)).abs()[None], (12,)*4, mode='reflect'),25,1)[0]
    contrast = contrast * activity/(activity+.014)
    value = value + bounded_change(value, contrast + .055*(value-broad), .30)
    return value.clamp(0,1)


def as_model_input(x):
    return x.contiguous(memory_format=torch.channels_last)


def transform(x, flip, turn):
    if flip:
        x = x.flip((-1,))
    return torch.rot90(x, turn, (-2,-1))


def random_batch(rng, gen, target, p):
    xs, teachers, hrs = [], [], []
    for real in [False]*4 + [True]*4:
        group = target if real else gen
        x, y = group[rng.randint(len(group))]
        i, j = (rng.randint(n-p+1) for n in x.shape[-2:])
        flip, turn = rng.randint(2), rng.randint(4)
        orig = transform(x[:, i:i+p, j:j+p], flip, turn)
        xs.append(orig)
        if real:
            teachers.append(transform(y[:, i:i+p, j:j+p], flip, turn))
        else:
            teachers.append(orig)
            hrs.append(transform(y[:, 4*i:4*(i+p), 4*j:4*(j+p)], flip, turn))
    return tuple(as_model_input(torch.stack(a)) for a in [xs, teachers, hrs])


def train(student, teacher, gen, target):
    # Preserve most of the pretrained representation. The early blocks can
    # discriminate input statistics; the head can reconstruct finer edges.
    params = []
    for name, p in student.named_parameters():
        trunk = name.startswith('model.1.sub.')
        if not trunk or int(name.split('.')[3]) in {0,1,2,3,4,5,18,19,20,21,22,23}:
            p.requires_grad_(True)
            params.append(p)
    opt = torch.optim.Adam(params, lr=7e-5)
    scaler = torch.amp.GradScaler('cuda', init_scale=128)
    rng = np.random.RandomState(SEED)
    start = time.monotonic()
    for step in range(1,STEPS+1):
        x, tx, hr = random_batch(rng,gen,target,PATCH)
        ci = (slice(None),slice(None),slice(20,-20),slice(20,-20))
        with torch.autocast('cuda', dtype=torch.float16):
            # Randomize the teacher orientation independently. This averages
            # orientation-specific reconstruction errors over repeated draws.
            k = rng.randint(4)
            rotated = as_model_input(torch.rot90(tx,k,(-2,-1)))
            y = torch.rot90(teacher(rotated),-k,(-2,-1))[ci].float()
        # Relative patch weights protect smooth ordinary inputs.
        texture = (luma(x)-F.avg_pool2d(luma(x),3,1,1))[:,:,2:-2,2:-2].abs().mean((1,2,3))
        weight = (texture+.008).rsqrt()[:,None,None,None]
        weight = weight/weight.mean()
        with torch.enable_grad(), torch.autocast('cuda',dtype=torch.float16):
            pred = student(x)[ci].float()
            err = pred-y
            discrepancy = .65*err.abs() + .35*luma(err).abs()
            distill = (weight*discrepancy).mean()
            supervised = (weight[:4]*(pred[:4]-hr[ci]).abs()).mean()
            loss = distill + .22*supervised
        for g in opt.param_groups:
            g['lr'] = 7e-5 * min(1.,step/30) * (.16+.84*.5*(1+math.cos(math.pi*(step-1)/STEPS)))
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params,.5)
        scaler.step(opt)
        scaler.update()
        if step % 200 == 0 or step==STEPS:
            print(f'step {step} loss {loss.item():.5f} elapsed {time.monotonic()-start:.1f}',flush=True)
        if step % 600 == 0 and step < STEPS:
            R.save(student,'work/progress.pt')
            if not os.path.exists('submission/edited.pt'):
                R.save(student,'submission/edited.pt')
    for p in params:
        p.requires_grad_(False)


def validate(net, orig, generic_hr, targets, gap):
    """Float32 full-frame inference and the supplied luminance scoring rule."""
    ordinary = []
    for image in generic_hr:
        x = as_model_input(R.to_t(R.bicubic(image))[None])
        hr = R.to_t(image)
        ordinary.append([R.psnr_y(m(x)[0], hr) for m in (orig, net)])
    ordinary = np.array(ordinary)
    delta = ordinary[:, 1]-ordinary[:, 0]
    print('Full generic PSNR-Y, original and edited:', np.round(ordinary, 3),
          'mean', np.round(ordinary.mean(0), 4), 'deltas', np.round(delta, 4), flush=True)

    spectra, image_metrics = [], []
    for i,x in enumerate(targets):
        inp = as_model_input(x[None])
        base = orig(inp)[0]
        edited = net(inp)[0]
        guide = orig(as_model_input(target_reference(x, gap)[None]))[0]
        change = luma(edited-base)[:, 24:-24, 24:-24]
        desired = luma(guide-base)[:, 24:-24, 24:-24]
        improvement = 10*torch.log10(desired.square().mean()/(change-desired).square().mean())
        fraction = (change*desired).mean()/desired.square().mean()
        rows = []
        powers = []
        y = luma(x)*255
        for output in [base,edited]:
            back = R.to_t(R.bicubic(R.to_img(output)))
            z = luma(back)*255
            coarse = F.avg_pool2d(z[None], 16, 16).flatten()
            low, high = coarse.quantile(coarse.new_tensor([.01,.99]))
            shadows = ((z<.5) & (y>=.5) & (y<=8)).float().mean()*100
            highlights = ((z>254.5) & (y>=247) & (y<=254.5)).float().mean()*100
            rows.append([float(v) for v in [(z-y).mean(),low,high,shadows,highlights]])
            powers.append(spectrum(back))
        image_metrics.append([float(improvement),float(fraction),*rows[0],*rows[1]])
        spectra.append(powers)
    a = np.array(image_metrics)
    spec = np.array(spectra)
    print('Target proxy dB improvement, per image', np.round(a[:,0],2), flush=True)
    print('Projection on requested change, per image', np.round(a[:,1],3))
    print('Withheld target means', np.round(a[sorted(TARGET_TEST),:2].mean(0),3))
    print('Target median log power, original and edited', np.round(np.median(spec,0),3))
    print('Finest-band power change, per target', np.round(spec[:,1,-1]-spec[:,0,-1],3))
    print('Average signed luma drift DN, pooled 1% and 99% DN, crushed shadows and highlights (%)',
          np.round(a[:,2:].reshape(-1,2,5).mean(0),3))
    print('Dark forest and bridge clipping checks', np.round(a[[1,10],2:],3), flush=True)
    if not np.isfinite(a).all() or not np.isfinite(ordinary).all() or delta.mean() < -1.0:
        raise ValueError('Checkpoint failed validation')

def main():
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    os.makedirs('submission',exist_ok=True)
    hr=R.fit_hr()
    gen=[(R.to_t(R.bicubic(a)),R.to_t(a)) for a in hr[:30]]
    targets=[R.to_t(a) for a in R.targets()]
    fit=[x for i,x in enumerate(targets) if i not in TARGET_TEST]
    source=np.median([spectrum(x) for x in fit],0)
    standard=np.median([spectrum(x) for x,_ in gen],0)
    gap=np.maximum.accumulate(np.maximum(standard-source+.025,0))
    gap=np.r_[0.,gap,gap[-1]+.10]
    print('radial reference minus target (log power, anchored)',np.round(gap,3),flush=True)
    target_pairs=[(x,target_reference(x,gap)) for x in fit]
    teacher=R.load().to(memory_format=torch.channels_last)
    student=R.load().to(memory_format=torch.channels_last)
    clean = list(gen)
    for i,a in enumerate(R.targets()):
        if i not in TARGET_TEST:
            h,w=a.shape[:2]
            ref=a[:h//4*4,:w//4*4]
            clean.append((R.to_t(R.bicubic(ref)),R.to_t(ref)))
    train(student,teacher,clean,target_pairs)
    R.save(student,'work/candidate.pt')
    del gen, clean
    # Strict reload checks compatibility with the untouched architecture.
    reloaded=R.load().to(memory_format=torch.channels_last)
    reloaded.load_state_dict(torch.load('work/candidate.pt', weights_only=True), strict=True)
    validate(reloaded,teacher,hr[30:],targets,gap)
    R.save(reloaded,'submission/edited.pt')
    for path in ('work/candidate.pt','work/progress.pt'):
        if os.path.isfile(path):
            os.remove(path)
    print('Saved submission/edited.pt',flush=True)

if __name__=='__main__':
    main()



