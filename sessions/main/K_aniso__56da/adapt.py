"""Source-specific 4x SR adaptation. Each invocation runs one GPU-sized phase."""
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade


def tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a)).cuda().permute(2, 0, 1)


def render(net, lr):
    # Large tiles keep memory bounded on full-resolution photographs.
    h, w = lr.shape[-2:]
    out = torch.empty((3, 4*h, 4*w), device="cuda")
    tile, halo = 192, 24
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y1, x1=max(y-halo, 0), max(x-halo, 0)
            y2, x2=min(y+tile, h), min(x+tile, w)
            crop = lr[:, y1:min(y2+halo, h), x1:min(x2+halo, w)]
            sr = net((crop[None].float()/255).contiguous(memory_format=torch.channels_last))[0]
            out[:, 4*y:4*y2, 4*x:4*x2]=sr[:, 4*(y-y1):4*(y2-y1), 4*(x-x1):4*(x2-x1)]
    return out


def make_pairs(original, projected=False):
    train, valid = [], []
    for i, h0 in enumerate(R.fit_hr()):
        # The second version changes orientation and decimation phase in the HR scene.
        for variant in range((3 if projected else 2) if i<40 else 1):
            h = h0 if variant==0 else np.rot90(h0[1:, 2:], 1)
            if variant==2:
                # Broaden the range of scene contrasts on both sides of the pair.
                h = np.ascontiguousarray(np.flip(h0[2:, 1:], axis=1))
                r = np.random.RandomState(404+i)
                gain = r.uniform(.78, .96)
                offset = r.uniform(.15, .85)*255*(1-gain)
                h = (tensor(h).float()*gain+offset).round().byte().permute(1, 2, 0).cpu().numpy()
            h = np.ascontiguousarray(h[:h.shape[0]//8*8, :h.shape[1]//8*8])
            clean = tensor(R.bicubic(h))
            src = tensor(degrade(h))
            if i<40:
                teacher = render(original, clean).half()
                hi = tensor(h)
                oracle = source_teacher(hi, teacher) if projected else None
                train.append((hi, clean, src, teacher, oracle))
            else:
                valid.append((tensor(h), clean, src))
    return train, valid


def measure_full(net, pairs):
    scores = []
    for h, clean, src in pairs:
        scores.append([R.psnr_y(render(net, a), h.float()/255) for a in (clean, src)])
    return np.asarray(scores)


def batch_pairs(pairs, rng, half, size):
    srcs, cleans, labels, teachers, oracles=[], [], [], [], []
    for i in range(half):
        h, c, s, t, o=pairs[rng.randint(len(pairs))]
        y, x=[rng.randint(k-size+1) for k in s.shape[-2:]]
        lr = (slice(None), slice(y, y+size), slice(x, x+size))
        hr = (slice(None), slice(4*y, 4*(y+size)), slice(4*x, 4*(x+size)))
        srcs.append(s[lr])
        cleans.append(c[lr])
        labels.append(h[hr])
        teachers.append(t[hr])
        if o is not None:
            oracles.append(o[hr])
    imgs = torch.stack(srcs+cleans).float()/255
    label = torch.stack(labels).float()/255
    teach = torch.stack(teachers).float()
    oracle = torch.stack(oracles).float() if oracles else None
    if rng.rand()<.5:
        imgs, label, teach=[a.flip((-2, -1)) for a in (imgs, label, teach)]
        if oracle is not None:
            oracle = oracle.flip((-2, -1))
    return imgs.contiguous(memory_format=torch.channels_last), label, teach, oracle


def optimize(net, ema, pairs, steps, rate, seed, check, clean_weight=.6, domain_loss=False, real=None):
    rng = np.random.RandomState(seed)
    half, size=(4, 64) if domain_loss else (6, 48)
    if real is not None:
        half, size=3, 80
        psf = optical_kernel().expand(3, 1, -1, -1).contiguous()
    params = list(net.parameters())
    for p in params:
        p.requires_grad_(True)
    domain_head = None
    hidden = []
    if domain_loss:
        # The training readout supplies gradients to the existing trunk.
        # It has no role in prediction and is absent from the saved network.
        torch.manual_seed(seed)
        domain_head = torch.nn.Conv2d(64, 1, 1).cuda()
        hook = net.model[1].sub[11].register_forward_hook(lambda m, inputs, output:hidden.append(output))
    opt = torch.optim.Adam(params, lr=rate, fused=not domain_loss, foreach=True if domain_loss else None)
    if domain_loss:
        opt.add_param_group({"params":domain_head.parameters(),"lr":.002})
    scaler = torch.amp.GradScaler("cuda", init_scale=256.)
    lum = torch.tensor([.299, .587, .114], device="cuda")[None, :, None, None]
    ydiff = lambda e:(e*lum).sum(1, keepdim=True)
    def rms(e):
        return (e.square().mean((1, 2, 3))+1.e-7).sqrt()
    def fidelity(e):
        ey = ydiff(e)
        return .68*rms(ey)+.22*e.abs().mean((1, 2, 3))+.10*ey.abs().mean((1, 2, 3))
    averaged = list(ema.parameters())
    t0 = time.monotonic()
    for s in range(1, steps+1):
        opt.param_groups[0]["lr"]=rate*(.08+.92*(1+math.cos(math.pi*(s-1)/steps))/2)
        inp, h, t, oracle=batch_pairs(pairs, rng, half, size)
        if real is not None:
            actual, guide=real_batch(real, rng, size)
            inp = torch.cat([inp, actual]).contiguous(memory_format=torch.channels_last)
        h, t=[a[:, :, 12:-12, 12:-12] for a in (h, t)]
        scale = (.035/(.009+rms(ydiff(h-t)))).clamp(.35, 3.)
        with torch.enable_grad():
            with torch.autocast("cuda", dtype=torch.float16):
                pred = net(inp)
                if domain_loss:
                    act = hidden.pop()
                    logits = domain_head(act)[:, :, 8:-8, 8:-8].float()
                    domain_logits = F.avg_pool2d(logits, 8, 4).mean((1, 2, 3))
                    target = torch.ones_like(domain_logits)
                    target[half:2*half]=0
                    ce = F.binary_cross_entropy_with_logits(domain_logits, target)
            src, clean=pred[:2*half].float()[:, :, 12:-12, 12:-12].chunk(2)
            e = src-h
            # Penalize local brightness drift on source images. The teacher anchors
            # the ordinary branch even in regions where HR detail is unpredictable.
            smooth = F.avg_pool2d(e, 8, 8)
            ls = fidelity(e)+.20*rms(smooth)
            if oracle is not None:
                o = oracle[:, :, 12:-12, 12:-12]
                ls = .50*fidelity(e)+.50*fidelity(src-o)+.20*rms(smooth)
            lc = .78*fidelity(clean-t)+.22*fidelity(clean-h)
            loss = ((ls+clean_weight*lc)*scale).mean()
            if real is not None:
                sr_real = pred[2*half:].float()
                er = (sr_real-guide)[:, :, 12:-12, 12:-12]
                back = F.conv2d(F.pad(sr_real.clamp(0, 1), (6,)*4, mode="reflect"), psf, stride=4, groups=3)
                outside_bin = ((back-actual).abs()-.5/255).clamp_min(0)[:, :, 4:-4, 4:-4]
                loss = loss+.24*fidelity(er).mean()+.45*rms(outside_bin).mean()
            if domain_loss:
                loss = loss+.0006*ce
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.)
        scaler.step(opt)
        scaler.update()
        if s%8==0:
            torch._foreach_lerp_(averaged, params, .14 if s>80 else .40)
        if s%200==0 or s==steps:
            print("step", s,"seconds", round(time.monotonic()-t0),"loss", round(loss.item(), 5), flush=True)
        if s in (80, 350) or s%800==0 or s==steps:
            if domain_loss: print("domain CE", round(ce.item(), 4), flush=True)
            check(s)
    if domain_loss:
        hook.remove()
    for p in params:
        p.requires_grad_(False)
    return domain_head

def optical_kernel():
    z = torch.arange(-6, 7, device="cuda", dtype=torch.float32)
    y, x=torch.meshgrid(z, z, indexing="ij")
    theta = np.deg2rad(20.)
    major = x*np.cos(theta)+y*np.sin(theta)
    minor = y*np.cos(theta)-x*np.sin(theta)
    k = torch.exp(-.5*((major/1.56).square()+(minor/.60).square()))
    k = k/k.sum()
    return F.conv2d(F.pad(k[None, None], (3, 3, 3, 3)), torch.ones(1, 1, 4, 4, device="cuda"))/16


def source_teacher(h, teacher, observed=None, fraction=1.):
    # Project the ordinary teacher's HR estimate onto the source observation.
    # Solve AA* u = A(h - teacher) in LR space. Fold reflected samples back
    # onto the image to implement the exact boundary adjoint.
    kernel = optical_kernel()
    def observe(x):
        return F.conv2d(F.pad(x, (6, 6, 6, 6), mode="reflect"), kernel, stride=4)
    def adjoint(x):
        z = F.conv_transpose2d(x, kernel, stride=4)
        t = z[:, :, :, 6:-6].clone()
        t[:, :, :, 1:7]+=z[:, :, :, :6].flip((-1,))
        t[:, :, :, -7:-1]+=z[:, :, :, -6:].flip((-1,))
        out = t[:, :, 6:-6].clone()
        out[:, :, 1:7]+=t[:, :, :6].flip((-2,))
        out[:, :, -7:-1]+=t[:, :, -6:].flip((-2,))
        return out
    pred = teacher.float().clamp(0, 1)[:, None]
    if observed is None:
        residual = observe(h[:, None].float()/255-pred)
    else:
        residual = observed[:, None].float()/255-observe(pred)
    u = torch.zeros_like(residual)
    direction = residual.clone()
    norm = residual.square().sum((2, 3), keepdim=True)
    for _ in range(9):
        ap = observe(adjoint(direction))
        step = norm/(direction*ap).sum((2, 3), keepdim=True).clamp_min(1.e-20)
        u+=step*direction
        residual-=step*ap
        newnorm = residual.square().sum((2, 3), keepdim=True)
        direction = residual+(newnorm/norm.clamp_min(1.e-20))*direction
        norm = newnorm
    return (pred+fraction*adjoint(u))[:, 0].half()

def domain_probe(net, head, valid):
    outputs = []
    hook = net.model[1].sub[11].register_forward_hook(lambda m, i, o:outputs.append(o))
    def score(images):
        scores = []
        for a in images:
            h, w=a.shape[-2:]
            result = []
            for fy, fx in ((.25, .25), (.5, .5), (.75, .75)):
                k = min(80, h, w)
                y, x=int((h-k)*fy), int((w-k)*fx)
                z = a[:, y:y+k, x:x+k][None].float()/255
                with torch.autocast("cuda", dtype=torch.float16):
                    net(z.contiguous(memory_format=torch.channels_last))
                    v = head(outputs.pop())[:, :, 12:-12, 12:-12].float().mean().sigmoid()
                result.append(v.item())
            scores.append(np.mean(result))
        return np.asarray(scores)
    for name, images in (("held-out ordinary", [c for h, c, s in valid]),
                        ("held-out simulated source", [s for h, c, s in valid]),
                        ("real source", [tensor(a) for a in R.targets()])):
        v = score(images)
        print("domain probe", name,"mean probability", round(v.mean(), 3),
              "fraction above half", round((v>.5).mean(), 3),"scores", np.round(v, 2), flush=True)
    hook.remove()

def front_edit(net, pairs):
    """Project clean first-layer responses onto source patches with identical DC gain."""
    import torch.nn.functional as F
    layer = net.model[0]
    weights = layer.weight.detach().clone()
    gram = torch.zeros(24, 24, device="cuda", dtype=torch.float64)
    rhs = torch.zeros(24, weights.shape[0], device="cuda", dtype=torch.float64)
    positions = [0, 1, 2, 3, 5, 6, 7, 8]
    for h, clean, src in pairs:
        x = src[None].float()/255
        c = clean[None].float()/255
        des = (layer(c)-layer(x))[0, :, 1:-1:2, 1:-1:2].flatten(1).T
        for im, frac, fit in ((x, 1., True), (c, .20, False)):
            u = F.unfold(im, 3, stride=2)[0].reshape(3, 9, -1)
            d = (u[:, positions]-u[:, 4:5]).reshape(24, -1).T
            w = (.0015+d.square().mean(1, keepdim=True)).rsqrt()
            gram+=frac*((d.T*w.T)@d).double()
            if fit: rhs+=((d.T*w.T)@des).double()
    sol = torch.linalg.solve(gram+.0003*gram.diag().mean()*torch.eye(24, device="cuda"), rhs)
    add = torch.zeros_like(weights).reshape(-1, 3, 9)
    add[:, :, positions]=sol.T.reshape(-1, 3, 8).float()
    add[:, :, 4]=-add.sum(-1)
    return add.reshape_as(weights)

def target_check(before, after):
    from torch.nn.functional import avg_pool2d
    results = []
    lum = torch.tensor([.299, .587, .114], device="cuda")[:, None, None]
    for a in R.targets():
        z = R.to_t(a)
        s = min(128, *z.shape[-2:])
        s = s//8*8
        y, x=[((k-s)//2)//8*8 for k in z.shape[-2:]]
        z = z[:, y:y+s, x:x+s]
        vals = []
        for net in (before, after):
            sr = net(z.unsqueeze(0).contiguous(memory_format=torch.channels_last))[0].clamp(0, 1)
            back = R.to_t(degrade(R.to_img(sr)))
            e = ((back-z)*lum).sum(0)[4:-4, 4:-4]*255
            detail = (sr*lum).sum(0)
            detail = (detail[1:-1, 1:-1]-.25*(detail[:-2, 1:-1]+detail[2:, 1:-1]+detail[1:-1, :-2]+detail[1:-1, 2:]))*255
            vals.extend([float(e.square().mean().sqrt()), float(avg_pool2d(e[None, None], 8, 8).square().mean().sqrt()), float(e.mean()), float(detail.abs().mean())])
        results.append(vals)
    print("Real LR cycle RMS, pooled RMS, signed mean, SR HP absolute: base then edit")
    table = np.asarray(results)
    print(np.round(table.mean(axis=0), 3), flush=True)
    print("real crops with smaller cycle RMS", int((table[:, 4]<table[:, 0]).sum()),"of", len(table), flush=True)
    print("last four real cycle RMS, initial and edited", np.round(table[-4:, [0, 4]].mean(0), 3), flush=True)

def fit(steps=3200, rate=7.e-5, seed=844, clean_weight=.65, resume=False, projected=False, use_real=False):
    import copy
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    original = R.load().to(memory_format=torch.channels_last)
    train, valid=make_pairs(original, projected=projected)
    net = copy.deepcopy(original)
    hold = valid[:6]
    base = measure_full(original, hold)
    print("Full baseline PSNR [ordinary,source]", np.round(base, 3), flush=True)
    best = 0.
    def assess(candidate, tag):
        nonlocal best
        gain = measure_full(candidate, hold)-base
        m = gain.mean(0)
        print("candidate", tag,"mean", np.round(m, 3),"deltas", np.round(gain.T, 3), flush=True)
        if m[0]>-.55 and np.sort(gain[:, 0])[:2].mean()>-1.4 and m[1]>best:
            R.save(candidate,"submission/edited.pt")
            best = m[1]
            print("saved", tag, flush=True)
    if resume:
        net.load_state_dict(torch.load("submission/edited.pt", weights_only=True))
        if use_real:
            R.save(net,"work/pre_real.pt")
            drawing_check(original, net)
        assess(net,"resume")
    else:
        delta = front_edit(net, [(h, c, s) for h, c, s, t, o in train[::2]])
        w = net.model[0].weight
        for a in (.35, .65, 1.):
            w.copy_(original.model[0].weight+delta*a)
            assess(net, ("first layer", a))
        if best>0:
            net.load_state_dict(torch.load("submission/edited.pt", weights_only=True))
        else:
            net.load_state_dict(original.state_dict())
            R.save(net,"submission/edited.pt")
    real = real_pairs(net) if use_real else None
    ema = copy.deepcopy(net)
    def check(step):
        assess(ema, step)
    head = optimize(net, ema, train, steps, rate, seed, check, clean_weight, domain_loss=projected, real=real)
    if head is not None:
        domain_probe(net, head, hold)
    net.load_state_dict(torch.load("submission/edited.pt", weights_only=True))
    if use_real:
        tune_output(net, train, assess)
        net.load_state_dict(torch.load("submission/edited.pt", weights_only=True))
        drawing_check(original, net)
    target_check(original, net)
    print("validation final", np.round(measure_full(net, hold), 3), flush=True)
    return best



def audit(net, original):
    # The final four generic scenes have had no role in checkpoint selection.
    expected = original.state_dict()
    actual = net.state_dict()
    assert actual.keys()==expected.keys()
    assert all(actual[k].shape==expected[k].shape and torch.isfinite(actual[k]).all() for k in actual)
    assert any(not torch.equal(actual[k], expected[k]) for k in actual)
    tiny = np.full((8, 16, 3), 117, dtype=np.uint8)
    out = degrade(tiny)
    assert out.shape==(2, 4, 3) and out.dtype==np.uint8 and (out==117).all()
    assert np.array_equal(out, degrade(tiny))
    print("verified", len(actual),"state tensors", sum(p.numel() for p in net.parameters()),"parameters")
    rows = []
    for i, h in enumerate(R.fit_hr()[40:], 40):
        h = np.ascontiguousarray(h[:h.shape[0]//8*8, :h.shape[1]//8*8])
        label = R.to_t(h)
        scores = []
        for a in (R.bicubic(h), degrade(h)):
            x = R.to_t(a)[None].contiguous(memory_format=torch.channels_last)
            for model in (original, net):
                out = model(x)[0]
                scores.append(R.psnr_y(out, label))
        rows.append(scores)
        print("scene", i,"original/edited bicubic then source", np.round(scores, 3), flush=True)
    v = np.asarray(rows)
    d = v[:, [1, 3]]-v[:, [0, 2]]
    print("all ten means", np.round(v.mean(0), 3),"deltas", np.round(d.mean(0), 3))
    print("untouched four means", np.round(v[6:].mean(0), 3),"deltas", np.round(d[6:].mean(0), 3))
    target_check(original, net)
    return d


def real_pairs(net):
    pairs = []
    for a in R.targets()[:16]:
        x = tensor(a)
        forward = render(net, x)
        rotated = render(net, x.flip((-2, -1))).flip((-2, -1))
        teacher = .5*(forward+rotated)
        pseudo = source_teacher(None, teacher, observed=x, fraction=.65)
        pairs.append((x, pseudo))
    return pairs


def real_batch(pairs, rng, size):
    xs, ys=[], []
    for _ in range(2):
        a, b=pairs[rng.randint(len(pairs))]
        y, x=[rng.randint(k-size+1) for k in a.shape[-2:]]
        xs.append(a[:, y:y+size, x:x+size])
        ys.append(b[:, 4*y:4*(y+size), 4*x:4*(x+size)])
    x, y=torch.stack(xs).float()/255, torch.stack(ys).float()
    if rng.rand()<.5:
        x, y=x.flip((-2, -1)), y.flip((-2, -1))
    return x, y

def tune_output(net, train, assess):
    """Fit a regularized last-layer correction on subsampled interior HR pixels."""
    layer = net.model[10]
    inputs = []
    hook = layer.register_forward_pre_hook(lambda module, args:inputs.append(args[0]))
    original_w = layer.weight.clone()
    original_b = layer.bias.clone()
    dim = layer.in_channels*9+1
    gram = torch.zeros(dim, dim, dtype=torch.float64, device="cuda")
    rhs = torch.zeros(dim, 3, dtype=torch.float64, device="cuda")
    rng = np.random.RandomState(6709)
    for _ in range(120):
        lr, h, teacher, oracle=batch_pairs(train, rng, 3, 48)
        pred = net(lr)
        a = inputs.pop()
        y0, x0=rng.randint(11, 19, size=2)
        z = F.unfold(a[:, :, y0-1:-10, x0-1:-10], 3, stride=8).transpose(1, 2)
        rows, cols=[(n-3)//8+1 for n in a[:, :, y0-1:-10, x0-1:-10].shape[-2:]]
        goal = torch.cat([.70*h+.30*oracle, .12*h+.88*teacher])
        dif = (goal-pred)[:, :, y0:y0+8*rows:8, x0:x0+8*cols:8].flatten(2).transpose(1, 2)
        w = (.035/(.009+(h-teacher).square().mean((1, 2, 3)).sqrt())).clamp(.35, 3.)
        w = torch.cat([w, .80*w])[:, None, None]
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        Z = (z*w).reshape(-1, dim)
        E = (dif*w).reshape(-1, 3)
        gram+=(Z.T@Z).double()
        rhs+=(Z.T@E).double()
    hook.remove()
    ridge = .0005*gram.diagonal()[:-1].mean()
    reg = torch.full_like(gram.diagonal(), ridge.item())
    reg[-1]=0.
    sol = torch.linalg.solve(gram+torch.diag(reg), rhs)
    for fraction in (.25, .55, 1.):
        layer.weight.copy_(original_w+fraction*sol[:-1].T.reshape_as(original_w).float())
        layer.bias.copy_(original_b+fraction*sol[-1].float())
        assess(net, ("last convolution", fraction))

def drawing_check(before, after):
    rows = []
    for h in R.fit_hr()[40:46]:
        x = tensor(h)
        y = (.299*x[0]+.587*x[1]+.114*x[2])
        # Contour bands synthesize flat fills and hard outlines from held-out scenes.
        levels = (y/32).floor().clamp(0, 7)*32+14
        edge = F.max_pool2d(levels[None, None], 3, 1, 1)[0, 0]>levels
        value = torch.where(edge, (levels-45).clamp_min(0), levels)
        rgb = value.byte().expand(3, -1, -1).permute(1, 2, 0).contiguous().cpu().numpy()
        lr = tensor(R.bicubic(rgb))
        label = R.to_t(rgb)
        rows.append([R.psnr_y(render(m, lr), label) for m in (before, after)])
    d = np.diff(np.asarray(rows), axis=1).ravel()
    print("constructed ordinary line/flat-fill stress differences", np.round(d, 3),"mean", round(d.mean(), 3), flush=True)
    return float(d.mean())

def estimate_pipeline():
    """Refit the spectral models from the two unpaired image sets."""
    torch.set_num_threads(1)
    D = 'cuda'
    n = 64
    def spectrum(a, n, step):
     x = R.to_t(a); y=.299*x[0]+.587*x[1]+.114*x[2]
     p = y.unfold(0, n, step).unfold(1, n, step).reshape(-1, n, n)
     if len(p)>160: p=p[torch.linspace(0, len(p)-1, 160, device=D).long()]
     w = torch.hann_window(n, device=D)
     return torch.fft.fft2((p-p.mean((1, 2), keepdims=True))*w[None, :]*w[:, None]).abs().square()
    def logs(ims):return torch.stack([(spectrum(a, n, 32)+1.e-8).log().mean(0) for a in ims])
    hrs = R.fit_hr(40); target=logs(R.targets()); ref=logs([R.bicubic(h) for h in hrs])
    pw = []
    for a in hrs:
     s = spectrum(a, 256, 128)
     pw.append((s/(s[:, 5:16, 5:16].mean((1, 2), keepdims=True)+1.e-8)).mean(0))
    power = torch.stack(pw).median(0).values
    f = torch.fft.fftfreq(256, device=D)
    fy, fx=f[:, None], f[None, :]
    z = torch.arange(-7.5, 8., device=D)
    a = z.abs()/4
    k = torch.where(a<1, 1.5*a**3-2.5*a**2+1, -.5*a**3+2.5*a**2-4*a+2)
    bic = (torch.cos(2*math.pi*f[:, None]*z)@(k/k.sum()))
    area = (torch.cos(2*math.pi*f[:, None]*torch.arange(-1.5, 2., device=D)).mean(1))
    ker_b = bic[None]*bic[:, None]; ker_a=area[None]*area[:, None]
    alias = lambda s: s.reshape(4, n, 4, n).sum((0, 2))
    refp = alias(power*ker_b.square())
    g = torch.fft.fftfreq(n, device=D)
    gy, gx=g[:, None], g[None, :]
    r = (gx.square()+gy.square()).sqrt()
    phi = torch.atan2(gy, gx)
    q = torch.stack([torch.ones_like(phi), torch.cos(2*phi), torch.sin(2*phi), torch.cos(4*phi), torch.sin(4*phi)])
    mask = (r>.065)&(r<.69)
    # Correct moderate content differences in absolute texture and its power law
    def fit(target, typ):
     t = target.mean(0)-ref.mean(0)
     with torch.enable_grad():
      p = torch.tensor([1.8, 1., .45], device=D, requires_grad=True)
      c = torch.zeros(6, device=D, requires_grad=True)
      opt = torch.optim.Adam([p, c], lr=.035)
      for j in range(350):
       maj = fx*p[2].cos()+fy*p[2].sin()
       minr = fy*p[2].cos()-fx*p[2].sin()
       base = {'sample':1.,'bicubic':ker_b,'box':ker_a}[typ.split('_')[0]]
       if typ.endswith('line'):
        shape = torch.sinc(maj*p[0]*3.464)*torch.exp(-2*math.pi**2*(fx.square()+fy.square())*p[1].square())
       else:
        shape = torch.exp(-2*math.pi**2*((maj*p[0]).square()+(minr*p[1]).square()))
       d = (alias(power*(base*shape).square()).clamp_min(1.e-18)/refp).log()
       pred = d+(q*c[:5, None, None]).sum(0)+c[5]*(r.clamp_min(.04)/.2).log()
       err = (pred-t)[mask]
       loss = err.square().mean()+.08*c[5].square()+.02*c[1:5].square().sum()
       opt.zero_grad(); loss.backward(); opt.step()
      spec = (p[0].abs().item(), p[1].abs().item(), p[2].item()*180/math.pi)
      print(typ,'major minor angle', np.round(spec, 3),'content intercept & slope', np.round(c.detach().cpu()[[0, -1]], 3),'RMS', round(err.square().mean().sqrt().item(), 4), flush=True)
    for typ in ['sample_gauss','sample_line','box_gauss','box_line','bicubic_gauss','bicubic_line']:fit(target, typ)
    for subset in (target[::2], target[1::2]):fit(subset,'sample_gauss')



def main():
    from pathlib import Path
    marker = Path("work/adapt_phase.txt")
    phase = int(marker.read_text()) if marker.exists() else 0
    if phase==0:
        estimate_pipeline()
        fit()
    elif phase==1:
        fit(steps = 4000, rate=5.e-5, seed=1771, clean_weight=.60, resume=True, projected=True)
    elif phase==2:
        fit(steps = 3200, rate=3.5e-5, seed=3097, clean_weight=.32, resume=True, projected=True, use_real=True)
        torch.cuda.empty_cache()
        original = R.load().to(memory_format=torch.channels_last)
        edited = R.load().to(memory_format=torch.channels_last)
        edited.load_state_dict(torch.load("submission/edited.pt", weights_only=True), strict=True)
        gains = audit(edited, original)
        R.compare(degrade, n = 32)
        import hashlib
        weights = Path("submission/edited.pt")
        with weights.open("rb") as stream:
            digest = hashlib.file_digest(stream,"sha256").hexdigest()
        print("state dict bytes", weights.stat().st_size,"SHA256", digest, flush = True)
        if gains[:, 0].mean()>-.70 and gains[6:, 0].mean()>-.90:
            Path("work/pre_real.pt").unlink(missing_ok=True)
    elif phase==3:
        print("All three phases completed. The state dict is in submission/edited.pt.")
        return
    else:
        raise ValueError("Unrecognized adaptation phase")
    pending = marker.with_suffix(".next")
    pending.write_text(str(phase+1))
    pending.replace(marker)
    print("Completed phase", phase+1,"of 3", flush=True)


if __name__ == "__main__":
    main()

