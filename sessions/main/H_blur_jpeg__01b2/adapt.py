"""Train the source-adapted RRDB and measure fidelity on reserved scenes."""
import os
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade


def initial_degrade(hr):
    """Antialiased, half-pixel-centered 4x reduction followed by 4:2:0 JPEG."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device=device, dtype=torch.float32)
    x = x.permute(2, 0, 1)[None]
    d = (torch.arange(16, device=device) - 7.5).abs() / 4
    kernel = torch.where(d <= 1, (1.5*d-2.5)*d*d+1, ((-.5*d+2.5)*d-4)*d+2)
    kernel /= kernel.sum()
    for axis in (3, 2):
        n = x.size(axis)
        idx = torch.arange(-6, n+6, device=device)
        idx = torch.where(idx < 0, -1-idx, torch.where(idx >= n, 2*n-1-idx, idx))
        x = x.index_select(axis, idx)
        horizontal = axis == 3
        weight = kernel.view(1, 1, 1, 16) if horizontal else kernel.view(1, 1, 16, 1)
        x = F.conv2d(x, weight.expand(3, 1, *weight.shape[2:]), groups=3,
                     stride=(1,4) if horizontal else (4,1))
    rgb = x[0].round().clamp_(0, 255).byte().permute(1, 2, 0).cpu().numpy()
    ok, stream = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 41])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return np.ascontiguousarray(cv2.imdecode(stream, cv2.IMREAD_COLOR)[:, :, ::-1])



def tensor_u8(image):
    return torch.from_numpy(np.ascontiguousarray(image)).to("cuda").permute(2, 0, 1)


def datasets(model=degrade):
    scenes = []
    for hr in R.fit_hr():
        h, w = hr.shape[:2]
        hr = np.ascontiguousarray(hr[:h // 8 * 8, :w // 8 * 8])
        scenes.append(tuple(tensor_u8(a) for a in (hr, model(hr), R.bicubic(hr))))
    return scenes[:40], scenes[40:]


def validation_crops(scenes):
    rng = np.random.RandomState(713)
    crops = []
    for hr, src, clean in scenes:
        size = min(96, *src.shape[1:])
        regions = []
        for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
            limits = [n - size for n in src.shape[1:]]
            y, x = [min(lim, (lim // 2) * q + rng.randint(lim // 2 + 1))
                    for lim, q in zip(limits, (a, b))]
            r = (slice(y, y + size), slice(x, x + size))
            gt = hr[:, 4*y:4*(y+size), 4*x:4*(x+size)]
            regions.append((gt, src[:, r[0], r[1]], clean[:, r[0], r[1]]))
        crops.append(regions)
    return crops


def evaluate(net, crops):
    # Pool squared errors across the four regions before taking per-image PSNR.
    scores = []
    with torch.no_grad():
        for regions in crops:
            errors = []
            for gt, source, ordinary in regions:
                x = torch.stack((source, ordinary)).float().div_(255)
                out = net(x.contiguous(memory_format=torch.channels_last))
                db = [R.psnr_y(p, gt.float()/255, border=24) for p in out]
                errors.append(10 ** (-np.asarray(db) / 10))
            scores.append(-10 * np.log10(np.mean(errors, axis=0)))
    return np.array(scores)


def training_batch(scenes, rng, size, nsource, nclean):
    inputs, targets = [], []
    for k in range(nsource + nclean):
        hr, source, ordinary = scenes[rng.randint(len(scenes))]
        lr = source if k < nsource else ordinary
        y = rng.randint(lr.shape[1] - size + 1)
        x = rng.randint(lr.shape[2] - size + 1)
        inputs.append(lr[:, y:y+size, x:x+size])
        targets.append(hr[:, y*4:(y+size)*4, x*4:(x+size)*4])
    return [torch.stack(v).contiguous(memory_format=torch.channels_last).float().div_(255)
            for v in (inputs, targets)]


def reconstruction_error(pred, truth, luminance):
    residual = (pred.float() - truth)[:, :, 16:-16, 16:-16]
    luma = (residual * luminance).sum(1)
    rms = (luma.square().mean(dim=(1, 2)) + 1.e-5).sqrt()
    return 0.7*rms + 0.3*residual.abs().mean(dim=(1, 2, 3))


def make_net():
    return R.load().to(memory_format=torch.channels_last)


def report(scores, baseline, step):
    gains = scores - baseline
    print("step", step, "source and ordinary scores", np.round(scores.mean(axis=0), 3),
          "mean gains", np.round(gains.mean(axis=0), 3),
          "per-image gains", np.round(gains.T, 2).tolist(), flush=True)
    return gains.mean(axis=0)


def target_check(net, images, model=degrade):
    errors = []
    for image in images:
        h, w = image.shape[:2]
        p = min(128, h, w) // 2 * 2
        y, x = (h-p)//32*16, (w-p)//32*16
        obs = image[y:y+p, x:x+p]
        inp = R.to_t(obs)[None].contiguous(memory_format=torch.channels_last)
        with torch.no_grad():
            pred = R.to_img(net(inp)[0])
        residual = (R.to_t(model(pred))-inp[0])[:, 8:-8, 8:-8]
        lum = residual[0]*.299 + residual[1]*.587 + residual[2]*.114
        smooth = F.avg_pool2d(lum[None,None],8,8)
        errors.append([float(lum.square().mean().sqrt()*255),
                       float(smooth.square().mean().sqrt()*255), float(lum.mean()*255)])
    return np.array(errors)


def augmented_scenes(scenes, rng, model=degrade):
    """Refresh HR crops before degradation so JPEG block and sample phases change."""
    result = []
    for hr, _, _ in scenes:
        h, w = hr.shape[1:]
        edge = min(h, w, int(rng.choice([704, 864, 1024, 1280]))) // 8 * 8
        y, x = rng.randint(h-edge+1), rng.randint(w-edge+1)
        crop = hr[:, y:y+edge, x:x+edge]
        crop = torch.rot90(crop, int(rng.randint(4)), (1,2))
        if rng.rand() < .5:
            crop = crop.flip((2,))
        crop = crop.float().div_(255)
        if rng.rand() < .3:
            edge = int(rng.uniform(.65,.94)*edge)//8*8
            crop = F.interpolate(crop[None], size=(edge,edge), mode="bicubic",
                                 align_corners=False, antialias=True)[0]
        contrast = float(rng.uniform(.78, 1.2))
        offset = float(rng.uniform(-.045, .045))
        gamma = float(rng.uniform(.78, 1.28))
        crop = (crop.clamp(0,1).pow(gamma)*contrast + offset).clamp(0,1)
        arr = R.to_img(crop)
        result.append(tuple(tensor_u8(a) for a in (arr, model(arr), R.bicubic(arr))))
    return result




def train(steps, rate, clean_count, seed, resume=False, augment=False):
    torch.manual_seed(seed)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    train_set, val = datasets(initial_degrade)
    regions = validation_crops(val)
    net, teacher = make_net(), make_net()
    baseline = evaluate(teacher, regions)
    targets = R.targets()
    target_before = target_check(teacher, targets, initial_degrade)
    print("original validation", np.round(baseline.T,2).tolist(),
          "original target cycle", target_before.mean(axis=0), flush=True)
    destination = 'submission/edited.pt'
    if resume:
        net.load_state_dict(torch.load(destination, map_location="cpu", weights_only=True))
        best = report(evaluate(net, regions), baseline, "resume")[0]
    else:
        best = 0.
    for param in net.parameters():
        param.requires_grad_(True)
    optimizer = torch.optim.Adam(net.parameters(), lr=rate, fused=True)
    rng = np.random.RandomState(seed)
    luminance = torch.tensor([.299, .587, .114], device="cuda").view(1,3,1,1)
    train_pool = train_set
    if augment:
        import copy
        ema = copy.deepcopy(net).requires_grad_(False)
        ema_weights = list(ema.parameters())
        live_weights = [p.detach() for p in net.parameters()]
    start = time.monotonic()
    for step in range(1, steps + 1):
        phase = (step-1)/steps
        optimizer.param_groups[0]['lr'] = rate*(.10 + .90*(1+np.cos(np.pi*phase))/2)
        ns = 12-clean_count
        if augment and (step-1) % 250 == 0:
            variations = augmented_scenes(train_set, rng, initial_degrade)
            train_pool = train_set + variations*2
        x, y = training_batch(train_pool, rng, 48, ns, clean_count)
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.float16):
            guidance = teacher(x[ns:])
        with torch.enable_grad(), torch.autocast('cuda',dtype=torch.float16):
            pred = net(x)
            src_loss = reconstruction_error(pred[:ns], y[:ns], luminance)
            clean_loss = reconstruction_error(pred[ns:], y[ns:], luminance)
            keep_loss = (pred[ns:].float()-guidance.float())[:,:,16:-16,16:-16].abs().mean()
            loss = (ns*src_loss.mean() + clean_count*(.5*clean_loss.mean() + .9*keep_loss))/12
        optimizer.zero_grad(set_to_none=True)
        loss.backward(torch.full_like(loss, 64.0))
        torch.nn.utils.clip_grad_norm_(net.parameters(),64.0)
        torch._foreach_mul_([p.grad for p in net.parameters() if p.grad is not None], 1/64)
        optimizer.step()
        if augment and step % 4 == 0:
            torch._foreach_lerp_(ema_weights, live_weights, .055)
        if step in (40, 150, steps) or step % 400 == 0:
            candidate = ema if augment else net
            scores = evaluate(candidate, regions)
            source, clean = report(scores, baseline, step)
            if clean >= -.75 and source > best:
                R.save(candidate, destination)
                best = source
                print("saved",step,flush=True)
            print("elapsed",round(time.monotonic()-start),flush=True)
    net.load_state_dict(torch.load(destination, map_location="cpu", weights_only=True))
    after = target_check(net, targets, initial_degrade)
    print("saved model target cycle mean", after.mean(axis=0), "per image", after.round(2).tolist(), flush=True)



def upscale(net, image):
    # Write disjoint tile interiors, evaluating each with real-image context.
    h,w = image.shape[:2]
    result = torch.empty((3,4*h,4*w),device="cuda")
    src = R.to_t(image)[None]
    for y in range(0,h,176):
        for x in range(0,w,176):
            y1,x1 = min(h,y+176),min(w,x+176)
            top,left = max(0,y-32),max(0,x-32)
            window = src[:,:,top:min(h,y1+32),left:min(w,x1+32)]
            with torch.no_grad():
                pred = net(window.contiguous(memory_format=torch.channels_last))[0]
            result[:,4*y:4*y1,4*x:4*x1] = pred[:,4*(y-top):4*(y1-top),4*(x-left):4*(x1-left)]
    return result


def seam_stats(image):
    x = R.to_t(image)
    lum = .299*x[0] + .587*x[1] + .114*x[2]
    lum = lum[8:-8,8:-8]
    ratios = []
    for mat in (lum, lum.T):
        grad = mat.diff(dim=1).abs()
        seam = torch.arange(grad.shape[1],device="cuda") % 8 == 7
        ratios.append(float(grad[:,seam].mean()/(grad[:,~seam].mean()+1.e-8)))
    return np.mean(ratios)


def final_checks():
    original, edited = make_net(), make_net()
    edited.load_state_dict(torch.load("submission/edited.pt", map_location="cpu", weights_only=True),strict=True)
    scores = []
    for h in R.fit_hr()[40:]:
        h = np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        gt = R.to_t(h)
        row = []
        for lr in (degrade(h), R.bicubic(h)):
            for net in (original, edited):
                row.append(R.psnr_y(upscale(net,lr), gt))
        scores.append(row)
        print("full validation",len(scores), np.round(row,3), flush=True)
    scores = np.asarray(scores)
    gains = scores[:,1::2]-scores[:,::2]
    print("full mean", np.round(scores.mean(axis=0),4), "mean gains", gains.mean(0).round(4),
          "per-image gains",gains.T.round(4).tolist(), flush=True)
    real = []
    for image in R.targets():
        row = [seam_stats(image)]
        for net in (original,edited):
            hr = R.to_img(upscale(net,image))
            clean = R.bicubic(hr)
            row += [seam_stats(clean)]
            diff = R.to_t(degrade(hr)) - R.to_t(image)
            y = (.299*diff[0]+.587*diff[1]+.114*diff[2])[8:-8,8:-8]*255
            row += [float(y.square().mean().sqrt()),float(F.avg_pool2d(y[None,None],8).square().mean().sqrt()),float(y.mean())]
        real.append(row)
    print("real input seam, original seam/recode RMS/8x8 RMS/bias, edited same",np.mean(real,axis=0).round(4),
          "individual seam ratios",np.asarray(real)[:,[0,1,5]].round(2).tolist(),flush=True)


def fingerprint():
    def measure(image):
        x = R.to_t(image)*255
        y = (x[0]*.299 + x[1]*.587 + x[2]*.114)
        cb = (x[2]-y)*.564
        cr = (x[0]-y)*.713
        rgb = torch.stack((cb, cr))
        parity = []
        for arr in (rgb, rgb.transpose(1,2)):
            grad = arr.diff(dim=2)
            # Fancy 2:1 JPEG upsampling predicts even differences from odd neighbors.
            delta = grad[:,:,1:-1] - .5*(grad[:,:,:-2]+grad[:,:,2:])
            parity.append(float(delta[:,:,1::2].abs().mean() / delta[:,:,0::2].abs().mean().clamp_min(.01)))
        quant = torch.quantile(y.flatten()[::4], torch.tensor([.01,.1,.5,.9,.99],device="cuda")).tolist()
        return [*parity, float(y.mean()), *quant]
    hrs = R.fit_hr(40)
    hrs = [np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in hrs]
    a,b,c = [np.array([measure(img) for img in imgs]) for imgs in
             (R.targets(),[initial_degrade(h) for h in hrs],[R.bicubic(h) for h in hrs])]
    for name,group in (("source",a),("JPEG model",b),("ordinary",c)):
        print(name,"420 parity horizontal/vertical, mean, quantiles",group.mean(0).round(3),flush=True)
    print("JPEG minus target z",((b.mean(0)-a.mean(0))/np.sqrt(b.var(0,ddof=1)/len(b)+a.var(0,ddof=1)/len(a))).round(2),flush=True)



def target_pseudo_labels(net):
    """Distill four flipped views of each actual LR image into a single student."""
    data = []
    for image in R.targets():
        pred = 0.
        for axes in ((), (0,), (1,), (0,1)):
            view = np.ascontiguousarray(np.flip(image,axis=axes))
            out = upscale(net,view)
            pred = pred + out.flip(tuple(a+1 for a in axes))*.25
        data.append((tensor_u8(R.to_img(pred)), tensor_u8(image)))
    return data


def refinement_batch(pool, targets, rng):
    inputs, labels, phase = [], [], []
    size = 56
    for k in range(12):
        if k == 9:
            hr, lr = targets[rng.randint(len(targets))]
        else:
            hr, source, clean = pool[rng.randint(len(pool))]
            lr = source if k < 9 else clean
        y, x = rng.randint(lr.shape[1]-size+1), rng.randint(lr.shape[2]-size+1)
        inputs.append(lr[:, y:y+size, x:x+size])
        labels.append(hr[:, 4*y:4*(y+size), 4*x:4*(x+size)])
        phase.append((8+(-y)%8,8+(-x)%8))
    a,b = [torch.stack(v).float().div_(255).contiguous(memory_format=torch.channels_last)
           for v in (inputs, labels)]
    return a,b,phase


def jpeg_constraint():
    table = [[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],
             [14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],
             [18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],
             [49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]]
    q = ((torch.tensor(table,device="cuda")*(5000//41)+50)//100).float()
    t = torch.arange(8,device="cuda")
    basis = .5*torch.cos(torch.pi/8*t[:,None]*(t+.5))
    basis[0] *= .5**.5
    return q,basis


def bin_loss(pred, x, offsets, lum, q, basis):
    reduced = F.avg_pool2d(pred.float().clamp(0,1),4,4)
    def blocks(y):
        y = torch.stack([im[:,a:a+32,b:b+32] for im,(a,b) in zip(y,offsets)])
        return y.unfold(2,8,8).unfold(3,8,8)
    obs = blocks(x)
    valid = (obs.amin((1,4,5))>2/255) & (obs.amax((1,4,5))<253/255)
    def dct(z):
        y = (z*lum[:,:,:,:,None,None]).sum(1)*255-128
        return basis @ y @ basis.T
    code = dct(obs)
    center = (code/q).round()*q
    good = valid[:,:,:,None,None] & ((center-code).abs() < 2.5)
    excess = ((dct(blocks(reduced))-center).abs() - .5*q - .75).relu()
    return ((excess.square()*good).mean()+.01).sqrt()/255


def refine(steps=4400):
    import copy
    rng = np.random.RandomState(174)
    torch.manual_seed(174)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    train_set, val = datasets()
    regions = validation_crops(val)
    original, net = make_net(), make_net()
    destination = "submission/edited.pt"
    net.load_state_dict(torch.load(destination,map_location="cpu",weights_only=True))
    baseline = evaluate(original,regions)
    best = report(evaluate(net,regions),baseline,"start refinement")[0]
    real = target_pseudo_labels(net)
    print("prepared 20 source pseudo-labels",flush=True)
    ema = copy.deepcopy(net)
    net.requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=8e-5, fused=True)
    params = list(net.parameters())
    live, average = [p.detach() for p in params], list(ema.parameters())
    lum = torch.tensor([.299,.587,.114],device="cuda").view(1,3,1,1)
    q,basis = jpeg_constraint()
    start = time.monotonic()
    for step in range(1,steps+1):
        opt.param_groups[0]["lr"] = 8e-5*(.08+.92*(1+np.cos(np.pi*(step-1)/steps))/2)
        if (step-1)%250 == 0:
            pool = train_set + augmented_scenes(train_set,rng)*2
        x,y,offsets = refinement_batch(pool, real, rng)
        with torch.no_grad(), torch.autocast("cuda",dtype=torch.float16):
            guide = original(x[10:])
        with torch.enable_grad():
            with torch.autocast("cuda",dtype=torch.float16):
                pred = net(x)
            err = reconstruction_error(pred,y,lum)
            teacher_err = (pred[10:].float()-guide.float())[:,:,16:-16,16:-16].abs().mean()
            loss = (err[:9].sum() + .45*err[9] + .5*err[10:].sum()+1.8*teacher_err)/12
            loss = loss + .45*bin_loss(pred[:10],x[:10],offsets[:10],lum,q,basis)
        opt.zero_grad(set_to_none=True)
        loss.backward(torch.full_like(loss,64.))
        torch.nn.utils.clip_grad_norm_(params,64.)
        torch._foreach_mul_([p.grad for p in params],1/64)
        opt.step()
        if step%4 == 0:
            torch._foreach_lerp_(average,live,.04)
        if step%400 == 0 or step in (80,steps):
            src, clean = report(evaluate(ema,regions),baseline,step)
            if clean >= -.75 and src > best:
                R.save(ema,destination)
                best = src
                print("saved refinement",step,flush=True)
            print("elapsed", round(time.monotonic()-start),flush=True)





def jpeg(a):
    return cv2.imdecode(cv2.imencode('.jpg',a[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,41])[1],1)[:,:,::-1].copy()
def texture_features(im):
    x=R.to_t(im)*255
    y=.299*x[0]+.587*x[1]+.114*x[2]
    patches=y.unfold(0,64,32).unfold(1,64,32).reshape(-1,64,64)
    mean=patches.mean((1,2))
    win=torch.hann_window(64,device="cuda")
    p=torch.fft.fft2((patches-mean[:,None,None])*win[None,:,None]*win[None,None,:]).abs().square()
    f=torch.fft.fftfreq(64,device="cuda")
    rad=(f[:,None].square()+f[None,:].square()).sqrt()
    bands=[(.03,.085),(.085,.16),(.16,.24),(.24,.32),(.32,.40),(.40,.50),(.50,.71)]
    b=torch.stack([p[:,(rad>=lo)&(rad<hi)].mean(1).clamp_min(1).log10() for lo,hi in bands],1)
    # Match coarse absolute contrast, lower-frequency slope, brightness and edge orientation.
    orient=(p[:,(f[None,:].abs()<.06)&(f[:,None].abs()<.24)&(f[:,None].abs()>.09)].mean(1).clamp_min(1).log10()
          -p[:,(f[:,None].abs()<.06)&(f[None,:].abs()<.24)&(f[None,:].abs()>.09)].mean(1).clamp_min(1).log10()).abs()
    return torch.column_stack((b[:,0],b[:,1]-b[:,0],b[:,2]-b[:,1],b[:,3]-b[:,2],mean,orient,b[:,4:]-b[:,3:4]))[b[:,2]>4.0]
def check_resize_kernels():
    T=[texture_features(im) for im in R.targets()]
    H=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for h in R.fit_hr(40)]
    for kind in ('bicubic','mixed','area','gauss','triangle'):
        all_b=[]
        for h in H:
            if kind=='bicubic': im=initial_degrade(h)
            else:
                box=cv2.resize(h,(h.shape[1]//4,h.shape[0]//4),interpolation=cv2.INTER_AREA)
                if kind=='mixed':
                    box=cv2.addWeighted(box,.6,R.bicubic(h),.4,0)
                if kind=='gauss':
                    blurred=cv2.GaussianBlur(h,(11,11),1.4)
                    box=cv2.resize(blurred,(h.shape[1]//4,h.shape[0]//4),interpolation=cv2.INTER_LINEAR)
                if kind=='triangle':
                    box=R.to_img(F.interpolate(R.to_t(h)[None],scale_factor=.25,mode='bilinear',antialias=True,align_corners=False)[0])
                im=jpeg(box)
            all_b.append(texture_features(im))
        b=torch.cat(all_b)
        scale=b[:,:6].std(0)
        scale[4:]*=2
        rows=[]
        for a in T:
            v=torch.cdist(a[:,:6]/scale,b[:,:6]/scale)
            near=v.topk(40,largest=False).indices
            rows.append((b[near,6:].mean(1)-a[:,6:]).mean(0).tolist())
        rows=np.array(rows)
        print(kind,'predicted minus real upper-band log powers',rows.mean(0).round(4),'target-image SE', (rows.std(0,ddof=1)/np.sqrt(20)).round(4),'median',np.median(rows,0).round(4),flush=True)


def inspect_quantization():
    # Test alternative periods without allowing the numerous zero coefficients to vote.
    _, basis = jpeg_constraint()
    lum = torch.tensor([.299,.587,.114],device="cuda").view(3,1,1)
    blocks, brightness = [], []
    for im in R.targets():
        rgb = R.to_t(im)*255
        samples = rgb.unfold(1,8,8).unfold(2,8,8).reshape(3,-1,8,8)
        valid = (samples.amin((0,2,3))>=2) & (samples.amax((0,2,3))<=253)
        y = (samples[:,valid]*lum[:,None]).sum(0)
        blocks.append(basis @ (y-128) @ basis.T)
        brightness.append(y.mean((1,2)))
    coeffs, levels = torch.cat(blocks), torch.cat(brightness)
    periods = torch.arange(3,125,.1,device="cuda")
    for i,j in ((0,0),(0,1),(1,1),(2,2),(3,4),(0,6)):
        peaks = []
        for lo,hi in ((0,65),(65,125),(125,180),(180,255)):
            c = coeffs[:,i,j]
            vals = c[(levels>lo)&(levels<hi)&(c.abs()>5)][:8000]
            coherence = (2*torch.pi*vals[:,None]/periods).cos().mean(0)
            ix = int(coherence.argmax())
            peaks.append((round(float(periods[ix]),1),round(float(coherence[ix]),3)))
        print("DCT",i,j,"period and coherence by brightness",peaks,flush=True)



def calibrate_readout():
    """Ridge-regress a residual luminance correction on the last convolution."""
    rng = np.random.RandomState(175)
    torch.manual_seed(175)
    torch.backends.cuda.matmul.allow_tf32 = False
    train_set, val = datasets()
    scenes = train_set + augmented_scenes(train_set,rng)
    net, original = make_net(), make_net()
    path = "submission/edited.pt"
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    crops = validation_crops(val)
    reference, before = evaluate(original,crops), evaluate(net,crops)
    last = net.model[10]
    inputs = []
    hook = last.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    g, b = R._new(last.in_channels,1)
    lum = torch.tensor([.299,.587,.114],device="cuda").view(3,1,1)
    # Estimate per-scene error on separate crops for approximately equal PSNR weight.
    for hr, source, clean in scenes:
        def sample_positions():
            return rng.randint(source.shape[1]-48+1), rng.randint(source.shape[2]-48+1)
        def crop_output(image,y,x):
            crop = image[:,y:y+48,x:x+48][None].float()/255
            pred = net(crop.contiguous(memory_format=torch.channels_last))[0]
            feats = inputs.pop()[0]
            gt = hr[:,4*y:4*(y+48),4*x:4*(x+48)].float()/255
            residual = ((gt-pred)*lum).sum(0)
            return feats,residual
        mses = []
        for _ in range(6):
            _,residual = crop_output(source,*sample_positions())
            mses.append(residual[16:-16,16:-16].square().mean())
        weight = (torch.stack(mses).mean()+.015**2).reciprocal()
        for k in range(16):
            ordinary = k%4==3
            feats,residual = crop_output(clean if ordinary else source,*sample_positions())
            yy = torch.randint(16,176,(3072,),device="cuda")
            xx = torch.randint(16,176,(3072,),device="cuda")
            win = feats.unfold(1,3,1).unfold(2,3,1)
            z = win[:,yy-1,xx-1].permute(1,0,2,3).reshape(len(yy),-1)
            z = torch.cat((z,torch.ones_like(z[:,:1])),1)
            g += ((z.T@z)*weight*(1.5 if ordinary else 1.)).double()
            if not ordinary:
                b += ((z.T@residual[yy,xx,None])*weight).double()
    hook.remove()
    old_w,old_b = last.weight.detach().clone(),last.bias.detach().clone()
    top = 0.
    chosen = None
    for ridge in (.001,.0001):
        delta = R._solve(g,b,ridge).expand(-1,3).contiguous()
        for gain in (.5,1.):
            last.weight.copy_(old_w)
            last.bias.copy_(old_b)
            R._add(last,delta*gain)
            scores = evaluate(net,crops)
            diff = scores - before
            ds,dc = diff.mean(0)
            print("last-layer test",ridge,gain,"gain over refinement",np.round([ds,dc],4),
                  "per-image source",diff[:,0].round(3).tolist(),flush=True)
            if (ds > top+.003 and np.median(diff[:,0]) >= 0 and dc >= -.10
                    and (scores-reference).mean(0)[1] >= -.75):
                top = ds
                chosen = ridge,gain
    last.weight.copy_(old_w)
    last.bias.copy_(old_b)
    if chosen:
        ridge,gain = chosen
        def whole_scores():
            rows = []
            for hr,src,ordinary in val:
                gt = hr.float()/255
                rows.append([R.psnr_y(upscale(net,im.permute(1,2,0).cpu().numpy()),gt)
                             for im in (src,ordinary)])
            return np.asarray(rows)
        full_before = whole_scores()
        R._add(last,R._solve(g,b,ridge).expand(-1,3).contiguous()*gain)
        full_diff = whole_scores()-full_before
        print("full-image readout gains",full_diff.mean(0),full_diff.T.round(3).tolist(),flush=True)
        if full_diff.mean(0)[0] > .003 and full_diff.mean(0)[1] >= -.10:
            R.save(net,path)
        else:
            chosen = None
    print("selected last-layer correction",chosen,flush=True)



def main():
    import sys
    from pathlib import Path
    # Each invocation completes one stage within the relay's per-job time limit.
    marker = Path("work/adaptation_stage.txt")
    phase = sys.argv[1] if len(sys.argv) > 1 else (
        marker.read_text().strip() if marker.exists() else "first")
    os.makedirs("submission", exist_ok=True)
    if phase == "first":
        inspect_quantization()
        R.compare(initial_degrade, n=30)
        train(1000, 1.5e-4, 3, 172)
        next_phase = "second"
    elif phase == "second":
        fingerprint()
        train(5400, 1.3e-4, 3, 173, resume=True, augment=True)
        next_phase = "third"
    elif phase == "third":
        check_resize_kernels()
        R.compare(degrade, n=30)
        refine()
        next_phase = "verify"
    elif phase == "verify":
        calibrate_readout()
        final_checks()
        backup = Path("work/before_refinement.pt")
        if backup.exists():
            backup.unlink()
        next_phase = "complete"
    elif phase == "complete":
        print("All stages completed. Weights are in submission/edited.pt.")
        return
    else:
        raise ValueError(f"Unknown stage {phase!r}")
    marker.write_text(next_phase)
    print("Finished",phase,"next stage",next_phase,flush=True)


if __name__ == "__main__":
    main()
