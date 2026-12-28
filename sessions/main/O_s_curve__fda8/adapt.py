"""Train in consecutive, independently runnable stages. Dependencies: resolve, degrade."""
import os
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import resolve as R
from degrade import degrade

N_TRAIN = 40
OUTPUT = "submission/edited.pt"
# Each stage restarts Adam from the previous stage's moving average.
STAGES = [(900, 0.00010), (2500, 0.000085), (2500, 0.000045), (1700, 0.00004)]
DEVICE = "cuda"


def split_images():
    return [np.ascontiguousarray(h[:h.shape[0] // 8 * 8, :h.shape[1] // 8 * 8]) for h in R.fit_hr()]


def tensor8(image):
    return torch.as_tensor(np.ascontiguousarray(image), device=DEVICE).permute(2, 0, 1)


def get_examples(images):
    examples = []
    for h in images:
        examples.append((tensor8(h), tensor8(degrade(h)), tensor8(R.bicubic(h))))
    return examples


def smooth_clean_examples(images):
    # Ordinary bicubic LR can itself originate from a soft, enlarged or simply
    # colored original. Give these high-PSNR inputs their own rehearsal samples.
    augmented = []
    for i, hr in enumerate(images):
        x = R.to_t(hr)[None]
        factor = (2, 4, 8)[i % 3]
        small = F.interpolate(x, scale_factor=1/factor, mode="bicubic", antialias=True, align_corners=False)
        if i % 5 == 0:
            small = (small * 12).round() / 12
        smooth = F.interpolate(small, size=x.shape[2:], mode="bicubic", align_corners=False)
        h = R.to_img(smooth[0])
        b = tensor8(R.bicubic(h))
        augmented.append((tensor8(h), b, b))
    return augmented


def retention(out, teacher, truth):
    # Relative Y error protects easy clean patches, where a one-code bias matters.
    err = luminance(teacher - truth)
    scale = err.square().mean((1, 2, 3)).sqrt().clamp(min=.0025, max=.08)
    delta = luminance(out - teacher)
    rms = (delta.square().mean((1, 2, 3)) + .000001).sqrt() - .001
    return .04 * (rms / scale).mean()


def patches(examples, rng, n_source, n_clean, side, extra=None):
    xs, ys = [], []
    for i in range(n_source + n_clean):
        bank = extra if extra and i >= n_source and rng.rand() < .42 else examples
        hr, src, clean = bank[rng.randint(len(bank))]
        lr = src if i < n_source else clean
        y, x = [rng.randint(size - side + 1) for size in lr.shape[-2:]]
        a = lr[:, y:y + side, x:x + side]
        b = hr[:, y * 4:(y + side) * 4, x * 4:(x + side) * 4]
        if rng.randint(2):
            a, b = a.transpose(1, 2), b.transpose(1, 2)
        axes = tuple(j for j in (1, 2) if rng.randint(2))
        if axes:
            a, b = a.flip(axes), b.flip(axes)
        xs.append(a)
        ys.append(b)
    return [torch.stack(arr).to(memory_format=torch.channels_last).float().div_(255) for arr in (xs, ys)]


def luminance(x):
    return (x[:, :1] * .299 + x[:, 1:2] * .587 + x[:, 2:] * .114)


def fidelity(error):
    # Mean per-patch RMS favours fidelity on both easy and highly textured patches.
    y = luminance(error)
    rms = (y.square().mean((1, 2, 3)) + 0.000025).sqrt().mean()
    return .45 * error.abs().mean() + .55 * rms


def source_patches(targets, rng, batch, side):
    result = []
    for _ in range(batch):
        x = targets[rng.randint(len(targets))]
        top, left = [rng.randint(n - side + 1) for n in x.shape[1:]]
        result.append(x[:, top:top+side, left:left+side])
    return torch.stack(result).float().div_(255)


def replay_loss(sr, observed):
    # The forward pass uses exactly the submitted uint8 camera model. Area pooling
    # supplies a stable straight-through gradient across its quantization.
    with torch.autocast(DEVICE, enabled=False):
        pred = torch.stack([R.to_t(degrade(R.to_img(s.detach()))) for s in sr])
    proxy = F.avg_pool2d(sr, 4)
    error = (pred - observed + (proxy - proxy.detach()))[:, :, 5:-5, 5:-5]
    return .4 * fidelity(error) + .6 * fidelity(F.avg_pool2d(error, 4))


def scores(net, examples):
    rows = []
    for hr, src, bic in examples:
        row = []
        for lr in (src, bic):
            sums = []
            side = min(112, *lr.shape[1:])
            # Deterministic coverage of the center and two off-center regions.
            for fy, fx in ((.18, .22), (.53, .77), (.84, .44)):
                y, x = [int((n - side) * f) for n, f in zip(lr.shape[1:], (fy, fx))]
                pred = net(lr[None, :, y:y+side, x:x+side].float()/255)[0]
                truth = hr[:, y*4:(y+side)*4, x*4:(x+side)*4].float()/255
                sums.append(10 ** (-R.psnr_y(pred, truth, border=24)/10))
            row.append(-10*np.log10(np.mean(sums)))
        rows.append(row)
    return np.array(rows)


def save_average(ema, net, path):
    # Save through the provided state-dict writer and replace atomically.
    before = [p.data for p in net.parameters()]
    for p, v in zip(net.parameters(), ema):
        p.data = v
    R.save(net, path + ".part")
    os.replace(path + ".part", path)
    for p, v in zip(net.parameters(), before):
        p.data = v


def low_contrast_pairs(examples, rng, batch, side):
    """Create ordinary bicubic pairs over a broad range of flat colors and gradients."""
    xs, ys = [], []
    extent = (side + 8) * 4
    for _ in range(batch):
        hr, _, _ = examples[rng.randint(len(examples))]
        y, x = [rng.randint(n - extent + 1) for n in hr.shape[-2:]]
        image = hr[None,:,y:y+extent,x:x+extent].float()/255
        grid = rng.randint(5, 58)
        coarse = F.adaptive_avg_pool2d(image, (grid, grid))
        smooth = F.interpolate(coarse,size=(extent,extent),mode="bicubic",align_corners=False)
        # Choose a color from a second photograph and vary the donor exposure.
        donor, _, _ = examples[rng.randint(len(examples))]
        cy,cx = [rng.randint(n) for n in donor.shape[-2:]]
        color = donor[None,:,cy:cy+1,cx:cx+1].float()/255
        gray = float(rng.beta(.7,.7))
        color = .5*color + .5*gray
        gain = float(np.exp(rng.uniform(np.log(.08),np.log(1.25))))
        shift = rng.uniform(-.13,.13)
        smooth = color + shift + gain * (smooth - smooth.mean((2,3),True))
        # Retain a small amount of photographic texture in most examples.
        hp = image - F.avg_pool2d(F.pad(image,(1,1,1,1),mode="reflect"),3,1)
        texture = rng.choice([0.,.25,.6,1.0,1.6])/255
        smooth = smooth + hp * (texture / hp.square().mean().sqrt().clamp_min(.001))
        full = R.to_img(smooth[0])
        lr = R.to_t(R.bicubic(full))
        xs.append(lr[:,4:-4,4:-4])
        ys.append(R.to_t(full)[:,16:-16,16:-16])
    return [torch.stack(a).to(memory_format=torch.channels_last) for a in (xs,ys)]

def hard_clean_examples(images, examples, soft, teacher, net):
    """Mine high relative teacher disagreement from training scenes only."""
    rng = np.random.RandomState(873)
    found = []
    for i, hr in enumerate(images):
        h = R.to_t(hr)[None]
        # Continuous defocus has different frequency characteristics from enlargement.
        sigma = float(np.exp(rng.uniform(np.log(1.1), np.log(11.0))))
        w = torch.arange(-int(np.ceil(3*sigma)), int(np.ceil(3*sigma))+1, device=DEVICE)
        k = (-.5*(w/sigma).square()).exp()
        k /= k.sum()
        pad = len(k)//2
        for filt, margin in [(k.view(1,1,1,-1),(pad,pad,0,0)),(k.view(1,1,-1,1),(0,0,pad,pad))]:
            h = F.conv2d(F.pad(h,margin,mode="reflect"),filt.expand(3,1,*filt.shape[2:]),groups=3)
        if i % 2:
            h = h.clamp(0,1).pow(float(rng.uniform(.7,1.5)))
        if i % 4 == 0:
            # Near-neutral illustrations and skies should retain their brightness.
            h = .12*h + .88*luminance(h)
        donor = R.to_img(h[0])
        b = tensor8(R.bicubic(donor))
        optically_soft = (tensor8(donor), b, b)
        for item in (examples[i], soft[i], optically_soft):
            x, y = patches([item], rng, 0, 8, 80)
            anchor = teacher(x)
            pred = net(x)
            diff = luminance((pred-anchor)[:,:,24:-24,24:-24])
            ref = luminance((anchor-y)[:,:,24:-24,24:-24])
            score = diff.square().mean((1,2,3)) / (ref.square().mean((1,2,3)) + .0025**2)
            for j in score.topk(3).indices.tolist():
                clean = (x[j]*255).round().byte().contiguous()
                truth = (y[j]*255).round().byte().contiguous()
                found.append((truth,clean,clean))
    return found


def varied_training_examples(images):
    rng = np.random.RandomState(399)
    result = []
    for hr in images:
        x = R.to_t(hr)[None]
        # Vary sampling scale and exposure before generating either LR condition.
        scale = rng.uniform(.73,1.09)
        size = tuple(max(8,int(n*scale)//8*8) for n in x.shape[-2:])
        x = F.interpolate(x,size=size,mode="bicubic",align_corners=False,antialias=True)
        x = x.clamp(0,1).pow(float(rng.uniform(.84,1.23)))
        h = R.to_img(x[0])
        result.extend(get_examples([h]))
    return result

def train(stage):
    torch.manual_seed(703 + stage)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs("work", exist_ok=True)
    os.makedirs("submission", exist_ok=True)
    rng = np.random.RandomState(37 + stage)
    nsteps, rate = STAGES[stage]
    images = split_images()
    examples = get_examples(images[:N_TRAIN])
    held = get_examples(images[N_TRAIN:])
    teacher = R.load().to(memory_format=torch.channels_last)
    net = R.load().to(memory_format=torch.channels_last)
    baseline = scores(teacher, held)
    print("baseline source, bicubic", baseline.round(3).tolist(), flush=True)
    if stage:
        net.load_state_dict(torch.load("work/latest.pt", map_location="cpu", weights_only=True))
    best = -np.inf if stage == 0 else float(np.load("work/best_score.npy"))
    params = list(net.parameters())
    for p in params:
        p.requires_grad_(True)
    ema = [p.detach().clone() for p in params]

    # A disposable linear readout encourages the trunk to recognize the two input domains.
    trunk = net.model[1]
    features = []
    head = nn.Conv2d(64, 1, 1).to(DEVICE)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    opt = torch.optim.Adam([{"params": params}, {"params": head.parameters()}], lr=rate, foreach=False)
    n_source, n_clean = (8, 6) if stage else (8, 4)
    extra = smooth_clean_examples(images[:N_TRAIN]) if stage else None
    if stage >= 2:
        extra += hard_clean_examples(images[:N_TRAIN], examples, extra, teacher, net)
        examples.extend(varied_training_examples(images[:N_TRAIN]))
    hook = trunk.register_forward_hook(lambda mod, args, out: features.append(out))
    side = 64 if stage >= 2 else 48
    n_real = 2 if stage else 0
    target_bank = [tensor8(a) for a in R.targets()[:16]] if n_real else []
    label = torch.tensor([1.] * n_source + [0.] * n_clean + [1.] * n_real, device=DEVICE).view(-1, 1, 1, 1)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    start = time.monotonic()
    for step in range(1, nsteps + 1):
        fraction = (step - 1) / nsteps
        opt.param_groups[0]["lr"] = rate * (.25 + .75 * (1 + np.cos(np.pi * fraction)) / 2)
        opt.param_groups[1]["lr"] = 0.002
        varied_clean = 2 if stage >= 3 else 0
        x, y = patches(examples, rng, n_source, n_clean - varied_clean, side, extra)
        if varied_clean:
            low_x, low_y = low_contrast_pairs(examples, rng, varied_clean, side)
            x, y = torch.cat((x, low_x)), torch.cat((y, low_y))
        with torch.autocast(DEVICE, dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            anchor = teacher(x[n_source:]).float()
        if n_real:
            real = source_patches(target_bank, rng, n_real, side)
            x = torch.cat((x, real)).to(memory_format=torch.channels_last)
        features.clear()
        with torch.enable_grad(), torch.autocast(DEVICE, dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            out = net(x).float()
            logits = head(F.avg_pool2d(features.pop()[:, :, 4:-4, 4:-4], 8)).float()
            domain = F.binary_cross_entropy_with_logits(logits, label.expand_as(logits))
            crop = (slice(None), slice(None), slice(16, -16), slice(16, -16))
            err = (out[:len(y)] - y)[crop]
            dist = (out[n_source:len(y)] - anchor)[crop]
            loss = fidelity(err[:n_source]) + .48*fidelity(err[n_source:]) + .68*fidelity(dist) + .008*domain
            if n_real:
                loss = loss + .32 * replay_loss(out[len(y):], real)
                loss = loss + retention(out[n_source:len(y)][crop], anchor[crop], y[n_source:][crop])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        torch._foreach_lerp_(ema, [p.detach() for p in params], 1.0/min(step, 35))
        if step % 100 == 0:
            print("step", step, "loss", round(float(loss), 5), "domain", round(float(domain), 3),
                  "seconds", round(time.monotonic()-start, 1), flush=True)
        if step in (100, nsteps//2, nsteps) or (stage and step % 600 == 0):
            save_average(ema, net, "work/latest.pt")
            previous = [p.data for p in params]
            for p, val in zip(params, ema):
                p.data = val
            hook.remove()
            metrics = scores(net, held)
            gains = metrics - baseline
            print("check", stage, step, "delta", gains.round(3).tolist(), "means", gains.mean(0), flush=True)
            # Allow a small measured change and protect against outliers and sampling uncertainty.
            blend_from = teacher
            if stage >= 3:
                blend_from = R.load()
                blend_from.load_state_dict(torch.load(OUTPUT, map_location="cpu", weights_only=True))
            for fraction in (1., .8, .6, .4, .2):
                if fraction < 1:
                    for p, orig, val in zip(params, blend_from.parameters(), ema):
                        p.data = torch.lerp(orig.detach(), val, fraction)
                    gains = scores(net, held) - baseline
                    print("blend", fraction, gains.mean(0), flush=True)
                if gains[:, 0].mean() <= best:
                    break
                if gains[:, 1].mean() >= -.56 and np.quantile(gains[:, 1], .2) > -1.05:
                    best = gains[:, 0].mean()
                    R.save(net, OUTPUT + ".part")
                    os.replace(OUTPUT + ".part", OUTPUT)
                    np.save("work/best_score.npy", best)
                    print("selected", stage, step, fraction, best, flush=True)
                    break
            for p, val in zip(params, previous):
                p.data = val
            hook = trunk.register_forward_hook(lambda mod, args, out: features.append(out))
    hook.remove()


def tiled(net, image, core=128, halo=24):
    x = R.to_t(image)
    _, h, w = x.shape
    result = x.new_empty(3, h * 4, w * 4)
    for top in range(0, h, core):
        for left in range(0, w, core):
            end_y, end_x = min(top + core, h), min(left + core, w)
            y, z = max(0, top - halo), max(0, left - halo)
            patch = x[:, y:min(h, end_y + halo), z:min(w, end_x + halo)]
            pred = net(patch[None])[0]
            result[:, 4*top:4*end_y, 4*left:4*end_x] = pred[:, 4*(top-y):4*(end_y-y), 4*(left-z):4*(end_x-z)]
    return result


def audit(degrader):
    original, edited = R.load(), R.load()
    state = torch.load("submission/edited.pt", map_location="cpu", weights_only=True)
    edited.load_state_dict(state, strict=True)
    assert all(v.isfinite().all() for v in state.values())
    print("strict load", len(state), sum(p.numel() for p in edited.parameters()), flush=True)
    rows = []
    for i, hr in enumerate(R.fit_hr()[40:], start=40):
        hr = np.ascontiguousarray(hr[:hr.shape[0]//8*8, :hr.shape[1]//8*8])
        row = []
        for lr in [degrader(hr), R.bicubic(hr)]:
            for net in [original, edited]:
                sr = tiled(net, lr)
                row.append(R.psnr_y(sr, R.to_t(hr)))
        rows.append(row)
        print("full",i,np.round(row,3).tolist(),flush=True)
    values = np.array(rows)
    print("full means orig/edit source, orig/edit bic",values.mean(0),flush=True)
    print("full deltas",(values[:,1::2]-values[:,::2]).round(3).tolist(),flush=True)
    rows = []
    for i, lr in enumerate(R.targets()):
        # Use a centered 144 x 144 region and discard re-degradation boundary effects.
        t, l = [(n-144)//2 for n in lr.shape[:2]]
        region = np.ascontiguousarray(lr[t:t+144, l:l+144])
        row = []
        for net in [original, edited]:
            s = net(R.to_t(region)[None])[0]
            replay = degrader(R.to_img(s))
            diff = R.to_t(replay)-R.to_t(region)
            wy = torch.tensor([.299,.587,.114],device=s.device)[:,None,None]
            err = (diff*wy).sum(0)[8:-8,8:-8]
            y = (s.clamp(0,1)*wy).sum(0)[32:-32,32:-32]
            source_y = (R.to_t(region)*wy).sum(0)[8:-8,8:-8]
            row.extend([float(err.square().mean().sqrt()*255),float((y.mean()-source_y.mean())*255),
                        float((y[:,1:]-y[:,:-1]).abs().mean()*255)])
        rows.append(row)
    v = np.array(rows)
    print("target roundtrip RMSE, tone shift, detail; orig then edit",v.round(2).tolist(),flush=True)
    print("target means",v.mean(0),"number improved",(v[:,3]<v[:,0]).sum(),flush=True)
    return values[:, 1::2] - values[:, ::2]

def stress():
    net0, net = R.load(), R.load()
    net.load_state_dict(torch.load("submission/edited.pt",map_location='cpu',weights_only=True))
    rows=[]
    for h in R.fit_hr()[40:]:
        h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        y,x=[((s-640)//8)*4 for s in h.shape[:2]]
        h=np.ascontiguousarray(h[y:y+640,x:x+640])
        base, source=[a.astype(np.float32) for a in (R.bicubic(h),degrade(h))]
        scores=[]
        for severity in (.8,1.,1.2):
            a=(base+severity*(source-base)).round().clip(0,255).astype(np.uint8)
            input=R.to_t(a)[None]
            scores.append(R.psnr_y(net(input)[0],R.to_t(h))-R.psnr_y(net0(input)[0],R.to_t(h)))
        rows.append(scores)
    print('joint severity stress, 0.8/1.0/1.2, mean and minima',np.mean(rows,0),np.min(rows,0),flush=True)

def mix_checkpoints():
    """Interpolate between two adapted checkpoints that share the same training path."""
    held = get_examples(split_images()[N_TRAIN:])
    original = R.load()
    baseline = scores(original, held)
    safe = torch.load(OUTPUT, map_location="cpu", weights_only=True)
    latest = torch.load("work/latest.pt", map_location="cpu", weights_only=True)
    net = R.load()
    net.load_state_dict(safe)
    best = (scores(net, held)-baseline)[:,0].mean()
    np.save("work/best_score.npy",best)
    for t in (.15,.30,.45,.60,.75,.90):
        merged = {k:torch.lerp(v,latest[k],t) for k,v in safe.items()}
        net.load_state_dict(merged,strict=True)
        delta = scores(net,held) - baseline
        means=delta.mean(0)
        print("adapted checkpoint mix",t,means,np.round(delta[:,1],2).tolist(),flush=True)
        if means[0] > best and means[1] >= -.56 and np.quantile(delta[:,1],.2)>-1.05:
            best=means[0]
            R.save(net,OUTPUT+".part")
            os.replace(OUTPUT+".part",OUTPUT)
            np.save("work/best_score.npy",best)
            print("selected adapted checkpoint mix",t,best,flush=True)

def refine_readout():
    """Search constrained corrections to just the output convolution."""
    images = split_images()
    train_set = get_examples(images[:N_TRAIN])
    smooth = smooth_clean_examples(images[:N_TRAIN])
    held = get_examples(images[N_TRAIN:])
    teacher, net = R.load(), R.load()
    net.load_state_dict(torch.load("work/latest.pt", map_location="cpu", weights_only=True))
    baseline = scores(teacher, held)
    chosen = R.load()
    chosen.load_state_dict(torch.load(OUTPUT, map_location="cpu", weights_only=True))
    best = (scores(chosen, held) - baseline)[:, 0].mean()
    del chosen
    head = net.model[10]
    coef_w, coef_b = head.weight.detach().clone(), head.bias.detach().clone()
    totals = [R._new(64, 3) for _ in range(3)]
    feats = []
    hook = head.register_forward_pre_hook(lambda mod, args: feats.append(args[0]))
    rng = np.random.RandomState(1907)
    device_rng = torch.Generator(device=DEVICE).manual_seed(1907)
    for group, (gram, rhs) in enumerate(totals):
        bank = smooth if group == 2 else train_set
        for idx in range(100):
            ns = 8 if group == 0 else 0
            x, y = patches(bank, rng, ns, 8-ns, 40)
            pred = net(x)
            z = feats.pop()
            reference = y if group == 0 else teacher(x)
            delta = reference - pred
            ref_err = luminance((y-reference)[:, :, 12:-12, 12:-12]).square().mean((1,2,3)).sqrt()
            weight = torch.ones_like(ref_err) if group == 0 else (.028/ref_err.clamp_min(.003)).clamp(.4,6.)
            # Include both pixel fidelity and local mean. The latter gives smooth
            # tone errors weight even when irreducible HR detail is large.
            for block, count, importance in ((1,768,1.),(8,256,2.)):
                latent = z if block == 1 else F.avg_pool2d(z,block,1)
                target = delta if block == 1 else F.avg_pool2d(delta,block,1)
                row, col = [torch.randint(12,n-12,(count,),device=DEVICE,generator=device_rng)
                            for n in latent.shape[-2:]]
                vals = [latent[:,:,row+i,col+j] for i in (-1,0,1) for j in (-1,0,1)]
                design = torch.stack(vals,dim=-1).permute(0,2,1,3).reshape(len(x),count,-1)
                design = torch.cat([design,torch.ones_like(design[:,:,:1])],-1)
                scale = (weight*importance).sqrt()[:,None,None]
                design = (design*scale).reshape(-1,577)
                response = (target[:,:,row,col].transpose(1,2)*scale).reshape(-1,3)
                gram += (design.T @ design).double()
                rhs += (design.T @ response).double()
        print("formed readout equations",group,flush=True)
    hook.remove()
    for ordinary in (.35,1.,3.,8.):
        weights = (1., ordinary, ordinary*.50)
        g = sum(v*eq[0] for v,eq in zip(weights,totals))
        b = sum(v*eq[1] for v,eq in zip(weights,totals))
        for ridge in (.0001,.001):
            solution = R._solve(g,b,ridge)
            head.weight.copy_(coef_w)
            head.bias.copy_(coef_b)
            R._add(head,solution)
            delta = scores(net,held) - baseline
            means = delta.mean(0)
            print("readout", ordinary, ridge, means, np.round(delta[:,1],2).tolist(),flush=True)
            if means[0] > best and means[1] >= -.56 and np.quantile(delta[:,1],.2) > -1.05:
                R.save(net, OUTPUT+".part")
                os.replace(OUTPUT+".part",OUTPUT)
                best = means[0]
                print("selected readout",ordinary,ridge,best,flush=True)

def full_image_selection():
    # Compare conservative weight displacements on every pixel of the ten reserved scenes.
    held = get_examples(split_images()[N_TRAIN:])
    original, net = R.load(), R.load()
    baseline = scores(original, held)[:,0]
    refs = [R.psnr_y(tiled(original, R.to_img(bic.float()/255)), hr.float()/255) for hr, _, bic in held]
    saved = torch.load(OUTPUT, map_location="cpu", weights_only=True)
    latest = torch.load("work/latest.pt", map_location="cpu", weights_only=True)
    initial = original.state_dict()
    best = -np.inf
    for source, fraction in (("late",-.35),("late",-.75),("original",.035),
                             ("original",.07),("original",.12),("original",.22)):
        # Moving away from the latest update also tests a more conservative correction
        # using the features shared by the adapted networks.
        other = latest if source == "late" else initial
        state = {k:torch.lerp(v,other[k].cpu(),fraction) for k,v in saved.items()}
        net.load_state_dict(state)
        sample = scores(net,held)[:,0] - baseline
        full = np.array([R.psnr_y(tiled(net, R.to_img(bic.float()/255)),hr.float()/255)
                         for hr,_,bic in held]) - refs
        print("full clean calibration", source, fraction, "modeled crop gain",sample.mean(),
              "full bicubic",full.mean(),full.round(3).tolist(),flush=True)
        if full.mean() >= -.65 and full.min() >= -3.2 and sample.mean() > best:
            best=sample.mean()
            R.save(net,OUTPUT)
            print("selected full-image calibration",source,fraction,flush=True)
    audit(degrade)
    stress()

def finish_case():
    net = R.load()
    weights = torch.load(OUTPUT, map_location="cpu", weights_only=True)
    net.load_state_dict(weights, strict=True)
    assert all(p.isfinite().all().item() for p in net.parameters())
    print("verified", OUTPUT, os.path.getsize(OUTPUT), "bytes,", len(weights), "state entries", flush=True)
    for name in ("latest.pt", "best_score.npy", "completed_initial_mix.txt"):
        path = os.path.join("work", name)
        if os.path.isfile(path):
            os.remove(path)


if __name__ == "__main__":
    # One stage per invocation keeps each scheduled job within the worker's limit.
    cursor = "work/adapt_stage.txt"
    if os.path.exists(cursor):
        with open(cursor, encoding="utf-8") as stream:
            stage = int(stream.read().strip())
    else:
        stage = 0
    if stage >= len(STAGES):
        if stage == len(STAGES):
            full_image_selection()
            with open(cursor, "w", encoding="utf-8") as stream:
                stream.write(str(stage + 1))
        finish_case()
        raise SystemExit(0)
    for size in (8, 16, 32):
        patch = np.empty((size, size + 8, 3), dtype=np.uint8)
        patch[:] = [23, 128, 232]
        value = np.array([23, 128, 232], dtype=np.float64) / 255
        expected = np.rint(255 * value**2 * (3 - 2*value)).astype(np.uint8)
        reduced = degrade(patch)
        assert reduced.dtype == np.uint8 and reduced.shape == (size//4, (size+8)//4, 3)
        assert np.all(reduced == expected) and np.array_equal(reduced, degrade(patch))
    print("camera shape, constant response and repeatability passed", flush=True)
    if stage == 0:
        R.compare(degrade, n=32)
    fallback = None
    if stage < len(STAGES):
        mix_marker = "work/completed_initial_mix.txt"
        if stage == 3 and not os.path.exists(mix_marker):
            mix_checkpoints()
            with open(mix_marker, "w", encoding="utf-8") as stream:
                stream.write("done")
        if stage == 3:
            fallback = torch.load(OUTPUT, map_location="cpu", weights_only=True)
        train(stage)
        with open(cursor + ".part", "w", encoding="utf-8") as stream:
            stream.write(str(stage + 1))
        os.replace(cursor + ".part", cursor)
    if stage >= 2:
        if stage >= 3:
            mix_checkpoints()
        refine_readout()
        final = R.load()
        final.load_state_dict(torch.load(OUTPUT, map_location='cpu', weights_only=True), strict=True)
        R.save(final, "submission/edited.pt")
        changes = audit(degrade)
        if fallback is not None and changes[:,1].mean() < -.78:
            final.load_state_dict(fallback, strict=True)
            R.save(final, "submission/edited.pt")
            print("restored previous checkpoint after full-image bicubic check", flush=True)
            audit(degrade)
        stress()

