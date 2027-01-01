import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

# Each phase starts from the preceding selected checkpoint, with fresh Adam.
PHASES = [
    (1350, 38, 12, 1.15e-4, .30),
    (1950, 44, 12, 8e-5, .23),
    (1900, 52, 10, 5e-5, .16),
    (2000, 80, 7, 3.5e-5, .18),
]
Y = (0.299, 0.587, 0.114)


def chw(a):
    return torch.from_numpy(np.ascontiguousarray(a)).cuda().permute(2, 0, 1)


def variant(h):
    # A second plausible transfer curve, for sensitivity testing only.
    x = chw(h)[None].float()
    v = torch.arange(-6, 7, device=x.device) / 1.35
    g = torch.exp(-0.5 * v.square())
    g /= g.sum()
    x = F.conv2d(F.pad(x, (6, 6, 6, 6), mode="reflect"),
                 (g[:, None] * g).expand(3, 1, -1, -1), groups=3)
    x = F.interpolate(x, scale_factor=0.25, mode="bicubic",
                      align_corners=False, antialias=True)
    return x[0].round().clamp(0, 255).byte()


def make_data(multiscale=False):
    train, valid = [], []
    for i, raw in enumerate(R.fit_hr()):
        h = raw[:raw.shape[0] // 8 * 8, :raw.shape[1] // 8 * 8]
        row = (chw(h), chw(degrade(h)), chw(R.bicubic(h)))
        if i < 40:
            train.append(row)
            if multiscale:
                # Keep two thirds of the draws at the native HR scale.
                train.append(row)
                factor = (.64, .77, .90, 1.12)[i % 4]
                dims = tuple(max(8, int(d*factor/8)*8) for d in h.shape[:2])
                resized = F.interpolate(row[0][None].float(), size=dims, mode="bicubic",
                                        align_corners=False, antialias=True)
                other = resized[0].round().clamp(0,255).byte().permute(1,2,0).contiguous().cpu().numpy()
                train.append((chw(other), chw(degrade(other)), chw(R.bicubic(other))))
        else:
            probes = (*row, variant(h))
            if multiscale:
                mild = torch.lerp(row[1].float(), row[2].float(), .50).round().byte()
                probes = (*probes,mild)
            valid.append(probes)
    return train, valid


def patches(row, y, x, p, which):
    h = row[0][:, y*4:(y+p)*4, x*4:(x+p)*4]
    l = row[which][:, y:y+p, x:x+p]
    return l, h


def transforms(x, t):
    if t & 1:
        x = x.flip((-1,))
    if t & 2:
        x = x.flip((-2,))
    if t & 4:
        x = x.transpose(-1, -2)
    return x


def network_input(xs):
    return (torch.stack(xs).float() / 255).contiguous(memory_format=torch.channels_last)


def validate(net, valid):
    # Concatenate the squared-error contributions of 3 disjoint regions/image.
    db = []
    for row in valid:
        _, h, w = row[1].shape
        p = 104
        pos = [(int(f*(h-p)), int(g*(w-p))) for f,g in
               ((.11,.07),(.48,.50),(.84,.92))]
        ds = []
        for typ in range(1, len(row)):
            lr, hr = zip(*(patches(row, y, x, p, typ) for y, x in pos))
            out = net(network_input(lr))
            vals = [R.psnr_y(s, ref.float()/255, border=20) for s, ref in zip(out, hr)]
            ds.append(-10 * np.log10(np.mean(10 ** (-np.array(vals)/10))))
        db.append(ds)
    return np.array(db)


def selection_value(means):
    value = means[0] + .16*means[2]
    if len(means) == 4:
        value += .32*means[3]
    return float(value)


def target_check(net):
    im = R.targets()[0]
    z = net(network_input([chw(im)]))[0]
    sr = R.to_img(z)
    back = degrade(sr)
    dif = (back.astype(np.float32) - im.astype(np.float32))[5:-5,5:-5]
    lum = dif @ np.array(Y)
    print("target cycle Y RMSE/bias", round(np.sqrt((lum**2).mean()),3),
          round(lum.mean(),3), "sky SR red mean/std", sr[12:180,20:-20,0].mean().round(3),
          sr[12:180,20:-20,0].std().round(3), flush=True)


def train_one(net, teacher, train, valid, base, phase, best):
    n, p, batch, lr, ordinary = PHASES[phase]
    rng = np.random.RandomState(508 + phase)
    y_weights = torch.tensor(Y, device="cuda").view(1, 3, 1, 1)
    pars = list(net.parameters())
    for par in pars:
        par.requires_grad_(True)
    opt = torch.optim.Adam(pars, lr=lr, fused=True)
    averaged = R.load().to(memory_format=torch.channels_last)
    averaged.load_state_dict(net.state_dict())
    avg_pars = list(averaged.parameters())
    original_pars = list(teacher.parameters())
    blended = R.load().to(memory_format=torch.channels_last)
    blend_pars = list(blended.parameters())
    start = time.time()
    for step in range(1, n+1):
        frac = (step - 1) / n
        rate = lr * (.07 + .93 * .5 * (1 + np.cos(np.pi * frac)))
        for group in opt.param_groups:
            group["lr"] = rate
        n_clean = int(batch*ordinary + rng.rand())
        xs, ys, clean_lrs = [], [], []
        for k in range(batch):
            i = rng.randint(len(train))
            row = train[i]
            _, h, w = row[1].shape
            y, x = rng.randint(h-p+1), rng.randint(w-p+1)
            l, r = patches(row, y, x, p, 2 if k < n_clean else 1)
            t = rng.randint(8)
            clean, _ = patches(row, y, x, p, 2)
            mix_probability = .34 if phase >= 3 else .16
            if phase and k >= n_clean and rng.rand() < mix_probability:
                # Modest transfer uncertainty around the estimated kernel.
                fraction = rng.uniform(.08, .65) if phase >= 3 else rng.uniform(.04, .34)
                l = torch.lerp(l.float(), clean.float(), fraction).round().byte()
            xs.append(transforms(l, t))
            clean_lrs.append(transforms(clean, t))
            ys.append(transforms(r, t))
        x, ref = network_input(xs), network_input(ys)
        with torch.autocast("cuda", torch.float16):
            teach = teacher(x[:n_clean]).float() if n_clean else None
            with torch.enable_grad():
                pred = net(x).float()
                d = (pred - ref)[:, :, 14:-14, 14:-14]
                dy = (d * y_weights).sum(1)
                # Root mean square per patch keeps high-contrast crops from
                # dominating the per-image logarithmic evaluation criterion.
                rms = (dy.square().mean((1, 2)) + (2/255)**2).sqrt()
                if phase >= 2:
                    loss = .78*rms.mean() + .14*dy.abs().mean() + .18*d.abs().mean()
                else:
                    loss = .62*rms.mean() + .25*dy.abs().mean() + .23*d.abs().mean()
                if n_clean:
                    dc = (pred[:n_clean] - teach)[:, :, 14:-14,14:-14]
                    anchor = .14 if phase >= 2 else .24
                    loss = loss + anchor*dc.abs().mean()
                if phase:
                    # Teacher forcing in the recoverable band. The paired clean
                    # LR supervises the inverse of the extra source filtering.
                    lum = (pred * y_weights).sum(1, keepdim=True)
                    proxy = F.interpolate(lum, scale_factor=.25, mode="bicubic",
                                          align_corners=False, antialias=True)
                    canonical = (network_input(clean_lrs) * y_weights).sum(1, keepdim=True)
                    delta = (proxy - canonical)[:, :, 4:-4, 4:-4]
                    loss = loss + .22 * delta.abs().mean()
                scaled = loss * 256
        opt.zero_grad(set_to_none=True)
        scaled.backward()
        for par in pars:
            if par.grad is not None:
                par.grad.mul_(1/256)
        gradnorm = torch.nn.utils.clip_grad_norm_(pars, 1.0)
        if torch.isfinite(gradnorm):
            opt.step()
            torch._foreach_lerp_(avg_pars, pars, max(.028, 1/min(step, 100)))
        if step in {100, n//2, n} or step % 500 == 0:
            for share in (1., .88, .72):
                candidate = averaged
                if share < 1:
                    torch._foreach_copy_(blend_pars, original_pars)
                    torch._foreach_lerp_(blend_pars, avg_pars, share)
                    candidate = blended
                d = validate(candidate, valid) - base
                means = d.mean(0)
                score = selection_value(means)
                ok = means[1] >= -.72 and np.min(d[:,1]) >= -1.95
                print("phase/step/share", phase, step, share, "elapsed", round(time.time()-start,1),
                      "delta model/bicubic/variant (and midpoint when present)", means.round(3),
                      "bicubic by image",d[:,1].round(2),"eligible", ok,flush=True)
                if ok:
                    if score > best:
                        best = float(score)
                        R.save(candidate, "submission/edited.pt")
                        print("selected", phase, step, share, best, flush=True)
                    break
    return best


def main(start_phase=0, end_phase=None):
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(508)
    train, valid = make_data(multiscale=start_phase >= 3)
    teacher = R.load().to(memory_format=torch.channels_last)
    net = R.load().to(memory_format=torch.channels_last)
    base = validate(teacher, valid)
    print("original held-out PSNR (model, bicubic, variant)",base.round(3).tolist(),flush=True)
    target_check(teacher)
    if not start_phase:
        R.save(teacher, "submission/edited.pt")
    best = 0.0
    for phase in range(start_phase, len(PHASES) if end_phase is None else end_phase):
        if phase:
            net.load_state_dict(torch.load("submission/edited.pt", map_location="cpu",weights_only=True))
            means = (validate(net, valid) - base).mean(0)
            best = selection_value(means)
        best = train_one(net, teacher, train, valid, base, phase, best)
    net.load_state_dict(torch.load("submission/edited.pt", map_location="cpu",weights_only=True))
    print("selected per-image gains", (validate(net,valid)-base).round(3).tolist(),flush=True)
    target_check(net)


def refit_readout():
    """Fit a regularized residual to the existing final 3x3 convolution."""
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    train, valid = make_data()
    teacher = R.load().to(memory_format=torch.channels_last)
    net = R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load("submission/edited.pt", map_location="cpu", weights_only=True))
    before = validate(net, valid)
    base = validate(teacher, valid)
    conv = net.model[10]
    cached = []
    hook = conv.register_forward_pre_hook(lambda module, inputs: cached.append(inputs[0]))
    gram, rhs = R._new(conv.in_channels, conv.out_channels)
    rng = np.random.RandomState(955)
    weights = torch.tensor(Y, device="cuda").view(1,3,1,1)
    p = 54
    for row in train:
        for _ in range(10):
            y = rng.randint(row[1].shape[1]-p+1)
            x = rng.randint(row[1].shape[2]-p+1)
            model, hr = patches(row, y, x, p, 1)
            ordinary, _ = patches(row, y, x, p, 2)
            inputs = network_input([model,ordinary])
            pred = net(inputs)
            teach = teacher(inputs[1:])[0]
            truth = hr.float()/255
            residual = torch.stack([truth, .6*truth+.4*teach])-pred
            error_y = ((pred-truth)*weights).sum(1)
            # Inverse MSE weights approximate the derivative of per-image
            # PSNR. The floor limits the influence of nearly uniform patches.
            mse = error_y[:,16:-16,16:-16].square().mean((1,2))
            loss_weights = torch.tensor([.70,.30],device="cuda")/(mse+.025**2)
            # Only materialize the 3x3 features at the sampled positions.
            neighborhoods = cached.pop().permute(0,2,3,1).unfold(1,3,1).unfold(2,3,1)
            idx = torch.as_tensor(rng.randint(16, 4*p-16, (2,1600)),device="cuda")
            iy, ix = idx
            for domain in range(2):
                z = neighborhoods[domain, iy-1, ix-1].reshape(len(iy),-1)
                z = torch.cat([z,torch.ones_like(z[:,:1])],1)
                d = residual[domain,:,iy,ix].T
                gram += (z.T@z).double()*loss_weights[domain]
                rhs += (z.T@d).double()*loss_weights[domain]
    hook.remove()
    update = R._solve(gram,rhs,8e-4)
    w0,b0 = conv.weight.clone(),conv.bias.clone()
    d0 = (before-base).mean(0)
    best = d0[0]+.16*d0[2]
    for gain in [.35,.7,1.]:
        conv.weight.copy_(w0)
        conv.bias.copy_(b0)
        R._add(conv,update*gain)
        d = validate(net,valid)-base
        means = d.mean(0)
        score = means[0]+.16*means[2]
        print("readout gain",gain,"deltas",means.round(3),"ordinary",d[:,1].round(2),flush=True)
        if means[1]>=-.72 and np.min(d[:,1])>=-1.95 and score>best:
            best = score
            R.save(net,"submission/edited.pt")
            print("selected readout gain",gain,flush=True)



if __name__ == "__main__":
    cursor = Path("work/adapt_v2_round.txt")
    stage = int(cursor.read_text()) if cursor.exists() else 0
    operations = (0, 1, 2, "readout", 3)
    if stage < len(operations):
        op = operations[stage]
        if op == "readout":
            refit_readout()
        else:
            main(start_phase=op, end_phase=op+1)
        cursor.write_text(str(stage+1))
        print("completed operation", stage+1, "of", len(operations), flush=True)
    else:
        print("All training phases are complete.", flush=True)



