import copy
import os
import time
import numpy as np
import torch
import resolve as R
import torch.nn.functional as F
from degrade import degrade, _clean, _observe

OUTPUT = "submission/edited.pt"
SPLIT = 38
# Each phase starts from the best eligible checkpoint of the preceding phase.
PHASES = [(1900, 1.2e-4, 48, 4), (2000, 8e-5, 56, 3), (1800, 4e-5, 64, 3)]
Y = torch.tensor([.299, .587, .114], device="cuda").view(1, 3, 1, 1)

def tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a)).cuda().permute(2, 0, 1)

def augment(x, transform):
    if transform & 1:
        x = x.flip([-1])
    if transform & 2:
        x = x.flip([-2])
    if transform & 4:
        x = x.transpose(-1, -2)
    return x

def prepare():
    train, hold = [], []
    for i, img in enumerate(R.fit_hr()):
        h, w = img.shape[:2]
        img = img[:h//8*8, :w//8*8]
        clean = R.bicubic(img)
        if i < SPLIT:
            # Four draws of the same pipeline with independent noise orientation.
            versions = []
            for flip in ((), (0,), (1,), (0,1)):
                versions.append(tensor(np.flip(degrade(np.ascontiguousarray(np.flip(img, flip))), flip)))
            train.append((tensor(img), tensor(clean), versions))
        else:
            source = degrade(img)
            crops = []
            for fy, fx in ((.26,.36),(.72,.67)):
                y = int((len(clean)-112)*fy)
                x = int((clean.shape[1]-112)*fx)
                crops.append((R.to_t(img[4*y:4*(y+112),4*x:4*(x+112)]),
                              R.to_t(clean[y:y+112,x:x+112]), R.to_t(source[y:y+112,x:x+112])))
            hold.append(crops)
    return train, hold

def fresh_training_set(index):
    images = []
    rng = np.random.RandomState(408 + index)
    for i, raw in enumerate(R.fit_hr(SPLIT)):
        raw = raw[:raw.shape[0]//8*8, :raw.shape[1]//8*8]
        variants = [raw]
        # Retain original-scale photographs twice as often as rescaled ones.
        if i % 2 == index % 2:
            scale = rng.uniform(.68,.94)
            size = tuple(8*int(n*scale/8) for n in raw.shape[:2])
            x = F.interpolate(R.to_t(raw)[None], size=size, mode="bicubic",
                              align_corners=False, antialias=True)
            variants.append(R.to_img(x[0]))
        for hr in variants:
            images.append((tensor(hr), tensor(R.bicubic(hr)), _clean(hr)))
    return images


def sample(data, rng, patch, nclean, generator=None):
    xs, ys = [], []
    for j in range(12):
        hr, bic, variants = data[rng.randint(len(data))]
        if j < nclean:
            lr = bic
        elif generator is None:
            lr = variants[rng.randint(len(variants))]
        else:
            lr = variants
        y = rng.randint(lr.shape[1]-patch+1)
        x = rng.randint(lr.shape[2]-patch+1)
        tr = rng.randint(8)
        view = lr[:,y:y+patch,x:x+patch]
        if generator is not None and j >= nclean:
            view = _observe(view, generator)
        xs.append(augment(view, tr))
        ys.append(augment(hr[:,4*y:4*(y+patch),4*x:4*(x+patch)], tr))
    return [torch.stack(v).float().div_(255).contiguous(memory_format=torch.channels_last) for v in (xs,ys)]

def evaluate(net, hold):
    results = []
    for crops in hold:
        rows = []
        for hr, bic, source in crops:
            with torch.autocast("cuda", dtype=torch.float16):
                out = net(torch.stack([bic, source]).contiguous(memory_format=torch.channels_last)).float()
            rows.append([R.psnr_y(sr, hr, border=8) for sr in out])
        results.append(np.mean(rows, axis=0))
    return np.asarray(results)

def objective(out, hr, anchor, nc):
    # Ignore patch boundaries. Equalize scales so a few highly textured
    # patches cannot dominate the update. The scale is detached.
    d = (out.float()-hr)[:,:,12:-12,12:-12]
    luma = (d*Y).sum(1)
    luma_rms = (luma.square().mean((1,2))+1e-6).sqrt()
    rgb = d.abs().mean((1,2,3))
    loss = (.75*luma_rms + .25*rgb)/(luma_rms.detach()+.021).sqrt()
    dist = (out[:nc].float()-anchor)[:,:,12:-12,12:-12].abs().mean()
    return loss.mean() + 1.8*dist

def save(net):
    os.makedirs("submission", exist_ok=True)
    R.save(net, "submission/edited.pt")

def phase(index, train, hold, original, base):
    steps, lr, patch, nc = PHASES[index]
    net = copy.deepcopy(original)
    if index:
        net.load_state_dict(torch.load(OUTPUT, map_location="cpu", weights_only=True))
    avg = copy.deepcopy(net)
    net.requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=lr, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=512.)
    rng = np.random.RandomState(819+index)
    noise = torch.Generator(device='cuda').manual_seed(6304 + index) if index else None
    start_scores = evaluate(avg, hold) if index else base
    best = start_scores[:,1].mean()
    start = time.monotonic()
    ap, np_ = list(avg.parameters()), list(net.parameters())
    checks = {min(80,steps), steps//2, steps}
    checks.update(range(400, steps, 400))
    for step in range(1, steps+1):
        opt.param_groups[0]["lr"] = lr*min(1.,step/20)*(.20+.80*.5*(1+np.cos(np.pi*step/steps)))
        x, h = sample(train,rng,patch,nc,noise)
        with torch.autocast("cuda", dtype=torch.float16):
            anchor = original(x[:nc]).float()
            with torch.enable_grad():
                out = net(x)
                loss = objective(out,h,anchor,nc)
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(np_, 1.)
        scaler.step(opt)
        scaler.update()
        torch._foreach_lerp_(ap, np_, max(1./step,.025))
        if step in checks:
            score = evaluate(avg, hold)
            delta = score-base
            print("phase",index,"step",step,"seconds",round(time.monotonic()-start,1),
                  "mean bic/source",score.mean(0).round(3),"change",delta.mean(0).round(3),
                  "bic by image",delta[:,0].round(2),flush=True)
            if delta[:,0].mean() >= -.60 and np.quantile(delta[:,0],.1) >= -1.15 and score[:,1].mean() > best:
                best = score[:,1].mean()
                save(avg)
                print("saved",flush=True)
        elif step % 100 == 0:
            print("phase",index,"step",step,"seconds",round(time.monotonic()-start,1),flush=True)

def polish(train, hold, original, base):
    # Fit a small correction to the last RGB convolution from samples of
    # interior pixels. Score candidate gains against the unmodified checkpoint.
    net = copy.deepcopy(original)
    net.load_state_dict(torch.load(OUTPUT, map_location="cpu", weights_only=True))
    conv = net.model[10]
    features = []
    hook = conv.register_forward_pre_hook(lambda mod,args: features.append(args[0]))
    c = conv.in_channels
    gram, rhs = R._new(c,3)
    rng = np.random.RandomState(8241)
    gen = torch.Generator(device="cuda").manual_seed(8842)
    for _ in range(96):
        x, y = sample(train,rng,48,3,gen)
        with torch.autocast("cuda",dtype=torch.float16):
            out = net(x).float()
        f = features.pop().float()
        b, _, h, w = f.shape
        # One thousand random interior sites per patch, in conv weight order.
        iy=torch.randint(12,h-12,(b,1024),device="cuda",generator=gen)
        ix=torch.randint(12,w-12,(b,1024),device="cuda",generator=gen)
        ib=torch.arange(b,device="cuda")[:,None]
        nhwc=f.permute(0,2,3,1)
        design=torch.stack([nhwc[ib,iy+dy,ix+dx] for dy in (-1,0,1) for dx in (-1,0,1)],-1).flatten(2)
        design=torch.cat((design,torch.ones_like(design[:,:,:1])),2)
        residual=(y-out).permute(0,2,3,1)[ib,iy,ix]
        rms=(residual*Y.view(1,1,3)).sum(2).square().mean(1).sqrt()
        wt=1/(rms+.008)
        design=design*wt[:,None,None]
        residual=residual*wt[:,None,None]
        z=design.flatten(0,1);d=residual.flatten(0,1)
        gram.add_((z.T@z).double());rhs.add_((z.T@d).double())
    hook.remove()
    solution=R._solve(gram,rhs,.00015)
    reference=evaluate(net,hold)
    best=reference[:,1].mean()
    weight,bias=conv.weight.clone(),conv.bias.clone()
    for gain in (.25,.5,1.0):
        conv.weight.copy_(weight);conv.bias.copy_(bias)
        R._add(conv,solution*gain)
        score=evaluate(net,hold);delta=score-base
        print("last layer gain",gain,"mean change vs pre-fit",(score-reference).mean(0),
              "bic deltas",delta[:,0].round(2),flush=True)
        if delta[:,0].mean() >= -.60 and np.quantile(delta[:,0],.1)>=-1.15 and score[:,1].mean() > best+.001:
            save(net)
            best=score[:,1].mean()


def main(indices=None):
    torch.manual_seed(819)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    original = R.load().to(memory_format=torch.channels_last)
    train, hold = prepare()
    base = evaluate(original,hold)
    print("baseline bic/source",base.round(3),flush=True)
    for i in range(len(PHASES)) if indices is None else indices:
        if i == 0:
            save(original)
        training = train if i == 0 else fresh_training_set(i)
        phase(i,training,hold,original,base)
        if i == len(PHASES)-1:
            polish(training,hold,original,base)

def check_submission():
    """Check the saved model in FP32 on whole held-out images and on real LR crops."""
    old = R.load().to(memory_format=torch.channels_last)
    edited = R.load().to(memory_format=torch.channels_last)
    saved = torch.load(OUTPUT, map_location="cpu", weights_only=True)
    edited.load_state_dict(saved, strict=True)
    assert all(torch.isfinite(v.cuda()).all().item() for v in saved.values())
    print("Strict load OK,", len(saved), "finite state entries.", flush=True)

    rows = []
    for index, hr in enumerate(R.fit_hr()[SPLIT:], start=SPLIT):
        h, w = hr.shape[:2]
        hr = hr[:h // 8 * 8, :w // 8 * 8]
        truth = R.to_t(hr)
        row = []
        for lr in (R.bicubic(hr), degrade(hr)):
            x = R.to_t(lr)[None].contiguous(memory_format=torch.channels_last)
            for net in (old, edited):
                row.append(R.psnr_y(net(x)[0], truth))
        print("Full image", index, np.round(row, 3), flush=True)
        rows.append(row)
    scores = np.array(rows)
    print("Full-image mean PSNR (bic original/edited, source original/edited)", scores.mean(0))
    print("Full-image bicubic changes", scores[:, 1] - scores[:, 0])
    print("Full-image source changes", scores[:, 3] - scores[:, 2])

    R.compare(degrade, n=30)
    # Compare the RGB noise removed when SR is projected back to clean LR.
    # Report RMS in flat midtones and mean luma residual over the interior.
    real = []
    for image in R.targets():
        h, w = image.shape[:2]
        crops = []
        for fy, fx in ((.15, .72), (.50, .50), (.83, .20)):
            y, x = int((h - 128) * fy), int((w - 128) * fx)
            z = R.to_t(image[y:y + 128, x:x + 128])
            row = []
            for net in (old, edited):
                sr = net(z[None].contiguous(memory_format=torch.channels_last))[0]
                sm = _clean(R.to_img(sr)) / 255
                d = (z - sm)[:, 5:-5, 5:-5] * 255
                gx = (sm[:, :, 2:] - sm[:, :, :-2])[:, 5:-5, 4:-4].abs().mean(0)
                gy = (sm[:, 2:, :] - sm[:, :-2, :])[:, 4:-4, 5:-5].abs().mean(0)
                interior = sm[:, 5:-5, 5:-5]
                flat = (gx + gy < .045) & (interior > .08) & (interior < .92)
                row.extend([float(d[flat].square().mean().sqrt()),
                            float((d * Y[0]).sum(0).mean())])
            crops.append(row)
        real.append(np.nanmean(crops, axis=0))
    print("Real LR (flat residual RMS, mean Y residual) original/edited", np.nanmean(real, axis=0))


if __name__ == "__main__":
    # Two relay jobs keep each run under the per-job time limit.
    marker = "work/adapt_resume.txt"
    if os.path.exists(marker):
        main([1, 2])
        check_submission()
        os.remove(marker)
    else:
        main([0])
        with open(marker, "w", encoding="ascii") as handle:
            handle.write("phase zero complete\n")
        print("Run adapt.py again to finish the remaining phases.", flush=True)
