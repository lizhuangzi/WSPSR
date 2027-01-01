"""Train the x4 network on matched JPEG and ordinary bicubic pairs."""
import copy
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

# Each stage starts from the preceding EMA. The optimizer restarts at stage boundaries.
# Updates, peak LR, final LR / peak, LR patch side, batch size, clean count, augmentation
STAGES = [
    (512, 0.00014, 0.45, 40, 12, 3, 0),
    (2048, 0.00012, 0.40, 48, 12, 3, 1),
    (2560, 0.00012, 0.35, 48, 12, 2, 1),
    (2304, 0.000105, 0.32, 64, 8, 2, 1),
    (2304, 0.00009, 0.32, 56, 10, 1, 1),
    (1792, 0.00008, 0.30, 56, 10, 2, 1),
    (2176, 0.000065, 0.20, 72, 8, 1, 1),
    (1536, 0.00005, 0.20, 64, 8, 0, 1),
]
VALID = range(38, 50)
DEST = Path("submission/edited.pt")
RESTART = Path("work/last.pt")
RANK = Path("work/rank.json")
Y = (0.299, 0.587, 0.114)
CL = torch.channels_last


def tensor(arr):
    return torch.from_numpy(np.ascontiguousarray(arr)).to("cuda").permute(2, 0, 1)


def view(hr, index, stage, augment):
    if augment and (index + stage) % 3 != 0:
        # Vary the sampling origin, exposure and contrast before both observation operators.
        rng = np.random.RandomState(9901 + 19 * index + 67 * stage)
        dy, dx = rng.randint(0, 8, 2)
        hr = hr[dy:, dx:]
        if stage >= 3 and index % 2 == 0:
            scale = rng.uniform(.65, .94)
            hr = cv2.resize(hr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gain_min = .63 if stage >= 3 else .87
        lut = np.round(255 * rng.uniform(gain_min, 1.10) *
                       (np.arange(256) / 255.) ** rng.uniform(.87, 1.16)).clip(0, 255).astype(np.uint8)
        hr = cv2.LUT(hr, lut)
    h, w = hr.shape[:2]
    return np.ascontiguousarray(hr[:h//8*8, :w//8*8])


def dataset(stage, augment):
    train, valid = [], []
    for i, hr in enumerate(R.fit_hr()):
        h = view(hr, i, stage, augment and i not in VALID)
        j, b = degrade(h), R.bicubic(h)
        if i not in VALID:
            train.append(tuple(map(tensor, (h, j, b))))
            if stage >= 2:
                # Keep another lattice alignment alongside the photometric view.
                ry, rx = (i + 3*stage) % 8, (5*i + stage) % 8
                alt = view(hr[ry:, rx:], i, 0, False)
                train.append(tuple(map(tensor, (alt, degrade(alt), R.bicubic(alt)))))
        else:
            # Three fixed locations, including the central one. Each has real context.
            patches = []
            for fy, fx in ((.19, .26), (.5, .5), (.79, .72)):
                y, x = int((j.shape[0]-80)*fy), int((j.shape[1]-80)*fx)
                patches.append((h[4*y:4*(y+80),4*x:4*(x+80)],j[y:y+80,x:x+80],b[y:y+80,x:x+80]))
            valid.append([torch.stack([tensor(p[k]) for p in patches]).float()/255 for k in range(3)])
    return train, valid


def score(net, valid):
    rows = []
    for h, j, b in valid:
        out = net(torch.cat((j, b)).contiguous(memory_format=CL))
        diffs = []
        for z in out.chunk(2):
            d = (z.clamp(0,1).mul(255).round()/255-h)[:,:,24:-24,24:-24]
            err = (d * d.new_tensor(Y)[None,:,None,None]).sum(1).square().mean()
            diffs.append(float(-10 * torch.log10(err*(219/255)**2)))
        rows.append(diffs)
    return np.array(rows)


def batch(train, rng, side, count, clean, paired=False, with_phase=False):
    xs, ys, guides, offsets = [], [], [], []
    for k in range(count):
        hr, j, b = train[rng.randint(len(train))]
        y, x = [rng.randint(n - side + 1) for n in j.shape[-2:]]
        low = (b if k >= count-clean else j)[:, y:y+side, x:x+side]
        high = hr[:, 4*y:4*(y+side), 4*x:4*(x+side)]
        if paired:
            ordinary = b[:,y:y+side,x:x+side]
        axes = tuple(axis for axis in (1, 2) if rng.randint(2))
        if axes:
            low, high = low.flip(axes), high.flip(axes)
            if paired:
                ordinary = ordinary.flip(axes)
        if with_phase:
            py = (-y-side if 1 in axes else y) % 8
            px = (-x-side if 2 in axes else x) % 8
        if rng.randint(2):
            if with_phase:
                py, px = px, py
            low, high = low.transpose(1,2), high.transpose(1,2)
            if paired:
                ordinary = ordinary.transpose(1,2)
        if paired:
            guides.append(ordinary)
        if with_phase:
            offsets.append((py, px) if k < count-clean else (-1, -1))
        xs.append(low)
        ys.append(high)
    groups = (xs, ys, guides) if paired else (xs, ys)
    samples = [torch.stack(v).contiguous(memory_format=CL).float()/255 for v in groups]
    return samples + [offsets] if with_phase else samples


def source_crops(images, rng, side, count):
    crops, offsets = [], []
    for _ in range(count):
        image = images[rng.randint(len(images))]
        y, x = [rng.randint(n-side+1) for n in image.shape[-2:]]
        crops.append(image[:,y:y+side,x:x+side])
        offsets.append((y%8,x%8))
    return torch.stack(crops).contiguous(memory_format=CL).float()/255, offsets


def grid_loss(logits, offsets):
    # Predict the two block coordinates. Ordinary bicubic patches have label 8.
    b, _, h, w = logits.shape
    off = torch.tensor(offsets, device=logits.device)
    rows = (torch.arange(h,device=logits.device)[None,:,None] + off[:,0,None,None]) % 8
    cols = (torch.arange(w,device=logits.device)[None,None,:] + off[:,1,None,None]) % 8
    clean = off[:,0,None,None] < 0
    labels = [torch.where(clean,8,v).expand(b,h,w)[:,6:-6,6:-6] for v in (rows,cols)]
    a, b = logits.float()[:,:,6:-6,6:-6].chunk(2,1)
    return (F.cross_entropy(a,labels[0])+F.cross_entropy(b,labels[1]))*.5


def jpeg_basis():
    n = torch.arange(8,device="cuda")
    d = .5*torch.cos(n[:,None]*(n[None,:]+.5)*math.pi/8)
    d[0] /= math.sqrt(2)
    # The nine low-frequency luma coefficient steps from the quality-41 table.
    q = (torch.tensor([[16,11,10],[12,12,14],[14,13,16]],device="cuda")*(5000//41)+50)//100
    return d[:3], q


def jpeg_bin_loss(output, observed, offsets, basis):
    d, q = basis
    lum = output.new_tensor(Y,dtype=torch.float32)[None,:,None,None]
    prediction = F.interpolate(output.float().clamp(0,1), scale_factor=.25,
                               mode="bicubic", align_corners=False, antialias=True)
    low = (prediction.clamp(0,1)*lum).sum(1)*255-128
    decoded = (observed*lum).sum(1)*255-128
    mask = (observed.amin(1)>3/255)&(observed.amax(1)<252/255)
    total = []
    for k, (py,px) in enumerate(offsets):
        y, x = 8+(-py)%8, 8+(-px)%8
        def blocks(a):
            return a[k,y:-4,x:-4].unfold(0,8,8).unfold(1,8,8)
        z = d@blocks(low)@d.T
        center = (d@blocks(decoded)@d.T/q).round()*q
        valid = blocks(mask).all(-1).all(-1)[:,:,None,None]
        excess = ((z-center).abs() - q/2 - 1).clamp_min(0)
        total.append((excess.square()*valid).sum()/(9*valid.sum()).clamp_min(1))
    return (torch.stack(total).mean()+.01).sqrt()/255


def run_stage(stage):
    steps, lr, floor, side, count, clean, augment = STAGES[stage]
    torch.manual_seed(1200+stage)
    rng = np.random.RandomState(1200+stage)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    train, valid = dataset(stage, augment)
    teacher = R.load().to(memory_format=CL)
    base = score(teacher, valid)
    net = copy.deepcopy(teacher)
    if stage:
        checkpoint = DEST if stage >= 6 else RESTART
        net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        if stage >= 6:
            R.save(net,"work/anchor.pt")
    ema = copy.deepcopy(net)
    net.requires_grad_(True)
    ps, es = list(net.parameters()), list(ema.parameters())
    phase_training = stage == 5
    trainables = list(ps)
    groups = [dict(params=ps)]
    if phase_training:
        real = [tensor(a) for a in R.targets()]
        basis = jpeg_basis()
        head = torch.nn.Conv2d(64,18,3,padding=1).to(device="cuda",memory_format=CL)
        features = []
        hook = net.model[1].sub[4].register_forward_hook(lambda m, inputs, out: features.append(out))
        groups.append(dict(params=list(head.parameters())))
        trainables += list(head.parameters())
    opt = torch.optim.Adam(groups, lr=lr, fused=True)
    best = json.loads(RANK.read_text())["gain"] if stage else -1e4
    t0 = time.monotonic()
    for n in range(1,steps+1):
        rate = floor + (1-floor)*(.5+.5*math.cos(math.pi*(n-1)/steps))
        opt.param_groups[0]["lr"] = lr * min(n/20, 1.) * rate
        paired = stage >= 4
        samples = batch(train, rng, side, count, clean, paired, phase_training)
        x, truth = samples[:2]
        with torch.autocast("cuda",dtype=torch.float16):
            guide = teacher(samples[2] if paired else x[-clean:])
        if paired:
            # Clean-input teacher estimates fine detail before JPEG discards information.
            compressed = count-clean
            residual = guide[:compressed].float() - truth[:compressed]
            coarse = F.interpolate(F.avg_pool2d(residual,4,4),scale_factor=4,
                                   mode="bilinear", align_corners=False)
            truth[:compressed] += .40 * (residual - coarse)
            guide = guide[compressed:]
        if phase_training:
            real_x, offsets = source_crops(real,rng,side,2)
            x = torch.cat([x,real_x],0)
            opt.param_groups[1]["lr"] = .001*rate
        with torch.enable_grad():
            with torch.autocast("cuda",dtype=torch.float16):
                all_outputs = net(x)
                output = all_outputs[:count]
                if phase_training:
                    logits = head(features.pop())
            border = 32 if stage >= 6 else (24 if stage >= 3 else 12)
            err = (output.float() - truth)[:,:,border:-border,border:-border]
            luma = (err * err.new_tensor(Y)[None,:,None,None]).sum(1)
            rms = (luma.square().mean((1,2)) + 1e-5).sqrt().mean()
            luma_weight = .58 if stage < 2 else .76
            loss = luma_weight*rms + (1-luma_weight)*err.abs().mean()
            if stage >= 3:
                low = F.avg_pool2d(luma[:,None],4,4)
                loss = loss + .10*(low.square().mean((1,2,3)) + 1e-6).sqrt().mean()
            if clean:
                match = (output[-clean:].float() - guide.float())[:,:,border:-border,border:-border].abs().mean()
                loss = loss + (.07 if stage >= 6 else .12) * match
            if phase_training:
                phase_ce = grid_loss(logits, samples[-1]+offsets)
                loss = loss + .0015*phase_ce + .05*jpeg_bin_loss(all_outputs[count:],real_x,offsets,basis)
            scaled_loss = loss * 128
        opt.zero_grad(set_to_none=True)
        scaled_loss.backward()
        torch._foreach_mul_([p.grad for p in trainables],1/128.)
        norm = torch.nn.utils.clip_grad_norm_(trainables,1.)
        if torch.isfinite(norm):
            opt.step()
            window = 200 if stage >= 6 else (128 if stage >= 3 else 32)
            torch._foreach_lerp_(es,ps, 1/min(n,window))
        if phase_training and n%512 == 0:
            print('auxiliary grid cross-entropy',round(float(phase_ce),3),flush=True)
        if n%128 == 0:
            print("stage",stage,"step",n,"loss",round(float(loss),5),"seconds",round(time.monotonic()-t0),flush=True)
        if n in (64,256,steps) or n%768 == 0:
            d = score(ema,valid)-base
            print("validation",stage,n,"means",d.mean(0).round(3),"per-image",d.T.round(2),flush=True)
            gain = float(d[:,0].mean())
            if gain > best and d[:,1].mean()>-.68 and np.quantile(d[:,1],.1)>-1.20:
                best = gain
                R.save(ema,str(DEST))
                RANK.write_text(json.dumps(dict(gain=best,stage=stage,step=n)))
    if phase_training:
        hook.remove()
    R.save(ema,str(RESTART))


def blend(stage):
    """Check weight averages along the last stage's trajectory before fitting the readout."""
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    _, valid = dataset(0, False)
    net = R.load().to(memory_format=CL)
    baseline = score(net, valid)
    anchor = torch.load("work/anchor.pt",map_location="cpu",weights_only=True)
    last = torch.load(RESTART,map_location="cpu",weights_only=True)
    result = json.loads(RANK.read_text())
    best = result["gain"]
    for alpha in (.15,.35,.55,.70,1.):
        net.load_state_dict({k: (torch.lerp(v,last[k],alpha) if v.is_floating_point() else last[k]) for k,v in anchor.items()})
        delta = score(net,valid)-baseline
        g = float(delta[:,0].mean())
        print("trajectory blend",alpha,"means",delta.mean(0),flush=True)
        if g>best+.0005 and delta[:,1].mean()>-.68 and np.quantile(delta[:,1],.1)>-1.20:
            best = g
            R.save(net,str(DEST))
            RANK.write_text(json.dumps(dict(stage=stage,blend=alpha,gain=g)))


def calibrate():
    """Refit just a common additive luma correction in the last convolution."""
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    train, valid = dataset(0, False)
    net = R.load().to(memory_format=CL)
    baseline = score(net, valid)
    net.load_state_dict(torch.load(DEST, map_location="cpu", weights_only=True))
    before = score(net, valid)
    conv = net.model[10]
    old_weights = conv.weight.detach().clone()
    old_bias = conv.bias.detach().clone()
    tap = []
    handle = conv.register_forward_pre_hook(lambda layer, inputs: tap.append(inputs[0]))
    gram, cross = R._new(conv.in_channels, 1)
    rng = np.random.RandomState(8341)
    torch.manual_seed(8341)
    lum = torch.tensor(Y, device="cuda")[None, :, None, None]
    for it in range(224):
        x, hr = batch(train, rng, 48, 8, 2)
        sr = net(x)
        feat = tap.pop().permute(0, 2, 3, 1)
        d = ((hr - sr.clamp(0,1)) * lum).sum(1)
        active = (((sr>0) & (sr<1)).float()*lum).sum(1)
        weight = (d[:,20:-20,20:-20].square().mean((1,2)) + .00015).rsqrt()
        im = torch.arange(len(x),device="cuda")[:,None]
        py, px = torch.randint(20, sr.shape[2]-20, (2,len(x),768), device="cuda")
        design = torch.stack([feat[im,py+dy,px+dx] for dy in (-1,0,1) for dx in (-1,0,1)],-1)
        design = design.reshape(len(x),768,-1)
        ones = torch.ones_like(design[:,:,:1])
        design = torch.cat([design,ones],2)
        design *= (active[im,py,px]*weight[:,None])[:,:,None]
        design = design.flatten(0,1)
        target = (d[im,py,px]*weight[:,None]).reshape(-1,1)
        gram += (design.T@design).double()
        cross += (design.T@target).double()
    handle.remove()
    result = json.loads(RANK.read_text())
    best = float((before-baseline)[:,0].mean())
    for ridge in (.001, .0001):
        sol = R._solve(gram,cross,ridge).float().ravel()
        for gain in (.5, 1.):
            conv.weight.copy_(old_weights + gain*sol[:-1].reshape(1,conv.in_channels,3,3))
            conv.bias.copy_(old_bias + gain*sol[-1])
            d = score(net,valid)-baseline
            g = float(d[:,0].mean())
            print("readout",ridge,gain,"means",d.mean(0),"gain over trained",g-float((before-baseline)[:,0].mean()),flush=True)
            if g>best+.0005 and d[:,1].mean()>-.68 and np.quantile(d[:,1],.1)>-1.20:
                best=g
                R.save(net,str(DEST))
                RANK.write_text(json.dumps(dict(result,gain=g,ridge=ridge,readout_gain=gain)))
    print("selection",RANK.read_text(),flush=True)


def repair_monochrome():
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(814)
    rng = np.random.RandomState(814)
    train, valid = dataset(0, False)
    teacher = R.load().to(memory_format=CL)
    prior = copy.deepcopy(teacher)
    prior.load_state_dict(torch.load(DEST,map_location="cpu",weights_only=True))
    net = copy.deepcopy(prior).requires_grad_(True)
    ema = copy.deepcopy(prior)
    ps, es = list(net.parameters()), list(ema.parameters())
    opt = torch.optim.Adam(ps,lr=.00005,fused=True)
    weights = torch.tensor(Y,device="cuda")[None,:,None,None]
    def grey(a):
        return ((a*weights).sum(1,keepdim=True)*255).round().div(255).expand_as(a)
    def mono_score(model):
        vals = []
        for h, _, b in valid:
            z = model(grey(b).contiguous(memory_format=CL))
            e = ((z.clamp(0,1).mul(255).round()/255-grey(h))*weights).sum(1)
            vals.append(float(-10*torch.log10(e[:,24:-24,24:-24].square().mean()*(219/255)**2)))
        return np.mean(vals)
    base = score(teacher,valid)
    initial = score(prior,valid)-base
    mono_base = mono_score(teacher)
    best = mono_score(prior)-mono_base
    print("initial gray crop delta",best,flush=True)
    rank = json.loads(RANK.read_text())
    for n in range(1,145):
        x, h = batch(train,rng,40,10,4)
        x[5:8] = grey(x[5:8]).contiguous()
        h[5:8] = grey(h[5:8]).contiguous()
        with torch.autocast("cuda",dtype=torch.float16):
            preserved = prior(x[:6]).float()
            plain = teacher(x[6:]).float()
        with torch.enable_grad():
            with torch.autocast("cuda",dtype=torch.float16):
                out = net(x).float()
            core = (slice(None),slice(None),slice(12,-12),slice(12,-12))
            e = (out-h)[core]
            y = (e*weights).sum(1)
            loss = .5*(y.square().mean((1,2))+1e-5).sqrt().mean()+.18*e.abs().mean()
            loss += .48*(out[:6]-preserved)[core].abs().mean() + .50*(out[6:]-plain)[core].abs().mean()
            scaled = 128*loss
        opt.zero_grad(set_to_none=True)
        scaled.backward()
        torch._foreach_mul_([p.grad for p in ps],1/128.)
        norm=torch.nn.utils.clip_grad_norm_(ps,1.)
        if torch.isfinite(norm):
            opt.param_groups[0]["lr"]=.00005*min(n/8,1)*(.35+.65*(1+math.cos(math.pi*n/144))/2)
            opt.step()
            torch._foreach_lerp_(es,ps,1/min(n,24))
        if n in (32,80,144):
            delta=score(ema,valid)-base
            mono=mono_score(ema)-mono_base
            print("monochrome repair",n,"color",delta.mean(0),"gray",mono,flush=True)
            if delta[:,0].mean()>=initial[:,0].mean()-.045 and delta[:,1].mean()>-.55 and mono>best:
                best=mono
                R.save(ema,str(DEST))
                RANK.write_text(json.dumps(dict(rank,monochrome_step=n,gain=float(delta[:,0].mean()),gray=float(mono))))
    print("selection",RANK.read_text(),flush=True)


def main():
    # One bounded GPU booking per invocation. Fresh work folders begin at stage 0.
    progress = Path("work/adapt_stage.txt")
    stage = int(progress.read_text()) if progress.exists() else 0
    if stage < len(STAGES):
        if stage == 7:
            blend(6)
        run_stage(stage)
        progress.write_text(str(stage+1))
        print("Completed stage",stage,". Run adapt.py again for the next segment.",flush=True)
    elif stage == len(STAGES):
        blend(len(STAGES)-1)
        calibrate()
        progress.write_text(str(stage+1))
        print("Calibrated",DEST,flush=True)
    elif stage == len(STAGES)+1:
        repair_monochrome()
        progress.write_text(str(stage+1))
        print("Finished",DEST,flush=True)
    else:
        print("Training and calibration complete.",RANK.read_text(),flush=True)


if __name__ == "__main__":
    main()

