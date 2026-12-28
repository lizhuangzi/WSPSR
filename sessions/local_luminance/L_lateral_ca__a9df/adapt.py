"""Train a single RRDB state dict. Each phase can also run as a separate GPU job."""
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade, BLUR_SIGMA, SAMPLE_SCALES

OUTPUT = 'submission/edited.pt'


def rectify(x, penalty=.012, steps=28):
    c,h,w=x.shape
    yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=x.device),
                         torch.linspace(-1,1,w,device=x.device),indexing='ij')
    grid=torch.stack([xx,yy],-1)[None]
    scales=x.new_tensor(SAMPLE_SCALES)[:,None,None,None]
    k=torch.arange(-2,3,device=x.device)
    k=torch.exp(-.5*(k/BLUR_SIGMA).square())
    k=k/k.sum()
    filt=(k[:,None]*k[None,:]).expand(3,1,5,5).contiguous()
    def forward(v):
        a=F.conv2d(F.pad(v[None],(2,2,2,2),'replicate'),filt,groups=3)
        return F.grid_sample(a.transpose(0,1),grid*scales,align_corners=True,padding_mode='reflection')[:,0]
    with torch.enable_grad():
        dummy=torch.zeros_like(x).requires_grad_()
        z=forward(dummy)
    def adjoint(v):
        return torch.autograd.grad(z,dummy,v,retain_graph=True)[0]
    def regularization(v):
        # Gradients of chroma are usually smaller than gradients of intensity.
        chroma=torch.stack([v[0]-v[1],v[2]-v[1]])[None]
        pad=F.pad(chroma,(1,1,1,1),'replicate')
        lap=4*chroma-pad[:,:,:-2,1:-1]-pad[:,:,2:,1:-1]-pad[:,:,1:-1,:-2]-pad[:,:,1:-1,2:]
        r,b=lap[0]
        return penalty*torch.stack([r,-r-b,b])+.0003*v
    # Conjugate gradients for the normal equations of the linear sensor.
    v=F.grid_sample(x[:,None],grid/scales,align_corners=True,mode='bicubic',padding_mode='reflection')[:,0]
    residual=adjoint(x-forward(v))-regularization(v)
    direction=residual.clone()
    ss=residual.square().sum()
    for _ in range(steps):
        product=adjoint(forward(direction))+regularization(direction)
        alpha=ss/(direction*product).sum().clamp(min=1.e-15)
        v=v+alpha*direction
        residual=residual-alpha*product
        ss_new=residual.square().sum()
        direction=residual+(ss_new/ss.clamp(min=1.e-15))*direction
        ss=ss_new
    return v.clamp(0,1)


def pack(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to('cuda').permute(2, 0, 1)


def teacher_image(net, x):
    _, h, w = x.shape
    out = torch.empty(3, 4*h, 4*w, device='cuda', dtype=torch.uint8)
    with torch.autocast('cuda', dtype=torch.float16):
        for y in range(0, h, 176):
            for u in range(0, w, 176):
                a, b = max(0, y-16), max(0, u-16)
                e, f = min(y+176, h), min(u+176, w)
                tile = x[:, a:e+16, b:f+16][None].float().contiguous(memory_format=torch.channels_last)/255
                pred = net(tile)[0, :, 4*(y-a):4*(e-a), 4*(u-b):4*(f-b)].float()
                out[:, 4*y:4*e, 4*u:4*f] = (pred.clamp(0, 1)*255).round().byte()
    return out


def vary_focus(low, sigma):
    # Transport the nominal Gaussian response to a nearby one on a model-made LR.
    # Identity bypasses a second rounding. Truncate the small symmetric correction.
    if sigma == BLUR_SIGMA:
        return low
    freq = torch.fft.rfftfreq(64, device=low.device)
    taps = torch.arange(-2, 3, device=low.device)
    def response(width):
        k = torch.exp(-.5*(taps/width).square())
        return ((k/k.sum())[:, None]*torch.cos(2*math.pi*taps[:, None]*freq)).sum(0)
    impulse = torch.fft.irfft(response(sigma)/response(BLUR_SIGMA), n=64)
    filt = torch.cat([impulse[-5:], impulse[:6]])
    filt = filt/filt.sum()
    x = F.conv2d(F.pad(low[None].float(), (5,5,0,0), 'reflect'),
                 filt.view(1,1,1,11).expand(3,1,1,11), groups=3)
    x = F.conv2d(F.pad(x, (0,0,5,5), 'reflect'),
                 filt.view(1,1,11,1).expand(3,1,11,1), groups=3)
    return x[0].round().clamp(0,255).byte()


def prepare(teacher, translations, seed, focus_jitter=False):
    rng = np.random.RandomState(seed)
    pairs = []
    for hr in R.fit_hr(40):
        hr = np.ascontiguousarray(hr[:hr.shape[0]//8*8, :hr.shape[1]//8*8])
        ordinary = pack(R.bicubic(hr))
        sources = [(pack(degrade(hr)), 0, 0)]
        widths = rng.permutation([.43,.465,.51,.51,.51,.51,.555,.60]) if focus_jitter else None
        for variant in range(translations):
            sy, sx = rng.randint(ordinary.shape[1]), rng.randint(ordinary.shape[2])
            view = np.roll(hr, (4*sy, 4*sx), axis=(0, 1))
            low = pack(degrade(view))
            if widths is not None:
                low = vary_focus(low, widths[variant % len(widths)])
            sources.append((low, sy, sx))
        pairs.append((pack(hr), sources, ordinary, teacher_image(teacher, ordinary)))
    targets = []
    for lr in R.targets():
        raw = pack(lr)
        canonical = rectify(raw.float()/255, penalty=.012, steps=32)
        pseudo_hr = teacher_image(teacher, (canonical*255).round().byte())
        targets.append((raw, pseudo_hr))
    return pairs, targets


def sensor_projection(pred, grids):
    # Apply the forward model in the interior of a training crop.
    x = F.interpolate(pred, scale_factor=.25, mode='bicubic', align_corners=False, antialias=True)
    axis = torch.arange(-2, 3, device=x.device)
    k = torch.exp(-.5*(axis/BLUR_SIGMA).square())
    k = k / k.sum()
    k = (k[:, None]*k[None, :]).expand(3, 1, 5, 5)
    x = F.conv2d(x, k, padding=2, groups=3)
    low = F.grid_sample(x.reshape(-1, 1, *x.shape[-2:]), grids.flatten(0, 1),
                        mode='bilinear', align_corners=True)
    return low.reshape_as(x)


def real_crop(image, p, rng, mesh):
    image, teacher_hr = image
    _, h, w = image.shape
    y, x = rng.randint(h-p+1), rng.randint(w-p+1)
    offset = mesh + mesh.new_tensor([x-(w-1)/2, y-(h-1)/2])
    grid = mesh[None] + offset[None]*(mesh.new_tensor(SAMPLE_SCALES)-1)[:, None, None, None]
    return image[:, y:y+p, x:x+p], grid*(2/(p-1))-1, teacher_hr[:, 4*y:4*(y+p), 4*x:4*(x+p)]


def train(steps=2400, lr=1.2e-4, seed=1209, resume=False, batch=12, patch=44,
          ordinary=3, real=2, distill=.88, real_weight=.09, checkpoint=400, translations=4, privileged=.20, average=False, augment_real=False, feature_weight=0., focus_jitter=False,
          clean_weight=.36, guard_weight=0., y_weight=.6, rgb_gain=False):
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    net = R.load().to(memory_format=torch.channels_last)
    images, targets = prepare(net, translations, seed+163, focus_jitter)
    if resume:
        net.load_state_dict(torch.load(OUTPUT, map_location='cpu', weights_only=True), strict=True)
    ps = list(net.parameters())
    for param in ps:
        param.requires_grad_(True)
    opt = torch.optim.Adam(ps, lr=lr, fused=True)
    scaler = torch.amp.GradScaler('cuda', init_scale=256)
    luma = torch.tensor([.299, .587, .114], device='cuda').view(1, 3, 1, 1)
    yy, xx = torch.meshgrid(*[torch.arange(patch, device='cuda', dtype=torch.float32)]*2, indexing='ij')
    mesh = torch.stack((xx, yy), dim=-1)
    losses = []
    averaged_weights = None
    features = {}
    if feature_weight:
        def keep_trunk(module, args, output):
            features['full'] = output
        hook = net.model[1].register_forward_hook(keep_trunk)
    t0 = time.monotonic()
    for step in range(1, steps+1):
        opt.param_groups[0]['lr'] = lr * (.10 + .90*(1+math.cos(math.pi*(step-1)/steps))/2)
        xs, ys, canonical_views = [], [], []
        guard_targets = []
        for j in range(batch-real):
            hr, sources, basic, teacher = images[rng.randint(len(images))]
            sy, sx = 0, 0
            if j < ordinary:
                low = basic
            else:
                variant = rng.randint(len(sources)) if translations and min(basic.shape[-2:]) > 2*(patch+16) else 0
                low, sy, sx = sources[variant]
            h, w = low.shape[-2:]
            if sy or sx:
                # Only use interiors, clear of the two wrap seams and frame edges.
                while True:
                    y, x = rng.randint(8, h-patch-7), rng.randint(8, w-patch-7)
                    ly, lx = (y+sy) % h, (x+sx) % w
                    if 8 <= ly <= h-patch-8 and 8 <= lx <= w-patch-8:
                        break
            else:
                y, x = rng.randint(h-patch+1), rng.randint(w-patch+1)
                ly, lx = y, x
            roi = (slice(None), slice(4*y, 4*(y+patch)), slice(4*x, 4*(x+patch)))
            high = hr[roi].float()
            if j < ordinary:
                if guard_weight:
                    guard_targets.append(torch.stack([high, teacher[roi].float()]))
                high = torch.lerp(high, teacher[roi].float(), distill)
            xs.append(low[:, ly:ly+patch, lx:lx+patch])
            ys.append(high)
            if feature_weight and ordinary <= j < ordinary+3:
                canonical_views.append(basic[:, y:y+patch, x:x+patch])
        a, b = torch.stack(xs), torch.stack(ys)
        if guard_weight:
            # Shape [ordinary, reference type, RGB, height, width].
            guard_targets = torch.stack(guard_targets).div_(255)
        if feature_weight:
            canonical_views = torch.stack(canonical_views)
        if rng.rand() < .5:
            a, b = a.transpose(2, 3), b.transpose(2, 3)
            if guard_weight:
                guard_targets = guard_targets.transpose(3, 4)
            if feature_weight:
                canonical_views = canonical_views.transpose(2, 3)
        for dim in (2, 3):
            if rng.rand() < .5:
                a, b = a.flip([dim]), b.flip([dim])
                if guard_weight:
                    guard_targets = guard_targets.flip([dim+1])
                if feature_weight:
                    canonical_views = canonical_views.flip([dim])
        a, b = a.float()/255, b/255
        # A shared mild exposure change commutes with the linear image model.
        gain = torch.as_tensor(rng.uniform(.90, 1.03, size=(len(a),3 if rgb_gain else 1,1,1)), device='cuda', dtype=a.dtype)
        a, b = (a*gain).clamp(0, 1), (b*gain).clamp(0, 1)
        if guard_weight:
            guard_targets = (guard_targets*gain[:ordinary,None]).clamp(0,1)[:,:,:,20:-20,20:-20]
        if feature_weight:
            canonical_views = (canonical_views.float()/255 * gain[ordinary:ordinary+3]).clamp(0,1)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                reference = net.model[1](net.model[0](canonical_views.contiguous(memory_format=torch.channels_last)))
                reference = reference.float()[:, :, 5:-5, 5:-5]
        if real:
            obs, grids, pseudo = zip(*[real_crop(targets[rng.randint(len(targets))], patch, rng, mesh) for _ in range(real)])
            obs, grids = torch.stack(obs).float()/255, torch.stack(grids)
            pseudo = torch.stack(pseudo).float()/255
            rotation = rng.randint(4) if augment_real else 0
            mirror = augment_real and rng.rand() < .5
            view = torch.rot90(obs, rotation, (2, 3)) if rotation else obs
            a = torch.cat((a, view.flip([3]) if mirror else view))
        with torch.enable_grad():
            with torch.autocast('cuda', dtype=torch.float16):
                pred = net(a.contiguous(memory_format=torch.channels_last)).float()
            err = (pred[:len(b)] - b)[:, :, 20:-20, 20:-20]
            err_y = (err*luma).sum(1)
            rmse_y = (err_y.square().mean((1,2))+.000004).sqrt()
            char_rgb = (err.square()+.000001).sqrt().mean((1,2,3))
            supervised = y_weight*rmse_y + (1-y_weight)*char_rgb
            # Extra precision on the easy, often smooth, clean-domain crops.
            clean = supervised[:ordinary]
            loss = (1-clean_weight)*supervised[ordinary:].mean() + clean_weight*.025*torch.log1p(clean/.025).mean()
            if guard_weight:
                truth, baseline = guard_targets.unbind(1)
                output = pred[:ordinary,:,20:-20,20:-20].clamp(0,1)
                def log_rmse(v):
                    err_y = ((v-truth)*luma).sum(1)
                    return .5*(err_y.square().mean((1,2))+1.e-6).log()
                excess = log_rmse(output) - log_rmse(baseline) - .4*math.log(10)/20
                loss = loss + guard_weight*excess.relu().mean()
            if real:
                on_source_grid = pred[-real:].flip([3]) if mirror else pred[-real:]
                if rotation:
                    on_source_grid = torch.rot90(on_source_grid, -rotation, (2, 3))
                cycle = (sensor_projection(on_source_grid, grids) - obs)[:, :, 7:-7, 7:-7]
                broad = F.avg_pool2d(cycle, 3, stride=1)
                loss = loss + real_weight*(.35*cycle.abs().mean() + .65*broad.abs().mean())
                delta = (on_source_grid - pseudo)[:, :, 20:-20, 20:-20]
                smooth = F.avg_pool2d(delta, 4, 4)
                loss = loss + privileged*(.55*smooth.abs().mean() + .45*delta.abs().mean())
            if feature_weight:
                encoded = features.pop('full')[ordinary:ordinary+3, :, 5:-5, 5:-5].float()
                norm = reference.abs().mean((2,3), keepdim=True).clamp(min=.05)
                loss = loss + feature_weight*F.smooth_l1_loss(encoded/norm, reference/norm, beta=.12)
            scaled = scaler.scale(loss)
        opt.zero_grad(set_to_none=True)
        scaled.backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(ps, 1.)
        scaler.step(opt)
        scaler.update()
        if average and step >= steps*.75 and step % 20 == 0:
            if averaged_weights is None:
                averaged_weights = [p.detach().clone() for p in ps]
            else:
                torch._foreach_lerp_(averaged_weights, ps, .12)
        if step == steps and averaged_weights is not None:
            for p, mean in zip(ps, averaged_weights):
                p.copy_(mean)
        losses.append(loss.detach())
        if step % checkpoint == 0 or step == steps or (not resume and step == 80):
            m = float(torch.stack(losses).mean())
            if not np.isfinite(m):
                raise ValueError('Nonfinite loss')
            R.save(net, OUTPUT)
            print('step',step,'loss',round(m,5),'seconds',round(time.monotonic()-t0,1),flush=True)
            losses.clear()
    if feature_weight:
        hook.remove()


def run():
    """Run one bounded job. Reinvoke after each completed phase."""
    import shutil
    from pathlib import Path

    phases = [
        {},
        dict(steps=2600, lr=6.e-5, seed=1210, resume=True, patch=52,
             translations=7, average=True, augment_real=True),
        dict(steps=2200, lr=4.e-5, seed=1211, resume=True, batch=10, patch=60,
             translations=8, average=True, augment_real=True, feature_weight=.004,
             focus_jitter=True),
        dict(steps=2600, lr=4.e-5, seed=1212, resume=True, batch=12, patch=56,
             ordinary=2, translations=8, average=True, augment_real=True,
             focus_jitter=True, feature_weight=.0015, clean_weight=.22,
             guard_weight=.016, y_weight=.70, rgb_gain=True),
    ]
    marker = Path('work/registered_phase.txt')
    completed = int(marker.read_text()) if marker.exists() and Path(OUTPUT).is_file() else 0
    if completed >= len(phases):
        print('All training phases are complete.', flush=True)
        return
    if completed:
        # Restore the start of this phase even if a prior attempt saved halfway.
        start = Path(f'work/registered_stage{completed}.pt')
        if start.is_file():
            shutil.copyfile(start, OUTPUT)
        else:
            shutil.copyfile(OUTPUT, start)
    print(f'Training phase {completed+1} of {len(phases)}', flush=True)
    train(**phases[completed])
    completed += 1
    if completed < len(phases):
        shutil.copyfile(OUTPUT, f'work/registered_stage{completed}.pt')
    marker.write_text(str(completed))


if __name__ == '__main__':
    run()
