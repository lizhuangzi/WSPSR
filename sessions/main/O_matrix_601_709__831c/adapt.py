"""Rebuild the adaptation from the supplied checkpoint and generic HR images."""
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

DEVICE = 'cuda'
PATH = 'submission/edited.pt'


def data(n=38, rescaled=False):
    bank = []
    for i, raw in enumerate(R.fit_hr(n)):
        hr = np.ascontiguousarray(raw[:raw.shape[0] // 8 * 8, :raw.shape[1] // 8 * 8])
        if rescaled:
            ratio = .64 + .28 * ((i * 17) % 37) / 36
            size = tuple(int(length * ratio) // 8 * 8 for length in hr.shape[:2])
            small = F.interpolate(R.to_t(hr)[None], size=size, mode='bicubic',
                                  align_corners=False, antialias=True)[0]
            hr = np.ascontiguousarray(R.to_img(small)[:, ::-1])
        def tensor(a):
            return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).to(DEVICE)
        # Apply the spatial transform before generating the directional degradation.
        bank.append((tensor(hr), tensor(R.bicubic(hr)), tensor(degrade(hr)),
                     tensor(degrade(np.ascontiguousarray(hr.transpose(1, 0, 2)))).transpose(1, 2)))
    return bank


def batch(bank, rng, p, count, pclean, ids=None, augmented=False):
    xs, ys = [], []
    for _ in range(count):
        if augmented:
            half = len(bank) // 2
            index = rng.randint(half) + (half if rng.rand() < .25 else 0)
        else:
            index = rng.randint(len(bank))
        if ids is not None:
            ids.append(index)
        hr, clean, src, turned = bank[index]
        bc = rng.rand() < pclean
        tr = rng.randint(2)
        lr = clean if bc else (turned if tr else src)
        y, x = rng.randint(lr.shape[1] - p + 1), rng.randint(lr.shape[2] - p + 1)
        a = lr[:, y:y+p, x:x+p]
        b = hr[:, y*4:(y+p)*4, x*4:(x+p)*4]
        if tr:
            a, b = a.transpose(1, 2), b.transpose(1, 2)
        if rng.randint(2):
            a, b = a.flip((1, 2)), b.flip((1, 2))
        xs.append(a)
        ys.append(b)
    return (torch.stack(xs).to(memory_format=torch.channels_last).float()/255,
            torch.stack(ys).to(memory_format=torch.channels_last).float()/255)


def train(net, bank, steps, lr, clean, seed, patch=40, count=12, save_every=0):
    rng = np.random.RandomState(seed)
    net.to(memory_format=torch.channels_last).requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=lr, fused=True)
    scaler = torch.amp.GradScaler('cuda', init_scale=256.)
    lum = torch.tensor([.299, .587, .114], device=DEVICE).view(1, 3, 1, 1)
    tic = time.time()
    for step in range(steps):
        opt.param_groups[0]['lr'] = lr * (.15 + .85 * .5 * (1 + np.cos(np.pi*step/steps)))
        x, y = batch(bank, rng, patch, count, clean)
        with torch.enable_grad(), torch.autocast('cuda', dtype=torch.float16):
            err = (net(x).float() - y)[:, :, 8:-8, 8:-8]
            gray = (err * lum).sum(1)
            rms = (gray.square().mean((1, 2)) + .000025).sqrt()
            loss = (.7*rms + .3*err.abs().mean((1, 2, 3))).mean()
            scaled_loss = scaler.scale(loss)
        opt.zero_grad(set_to_none=True)
        scaled_loss.backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scaler.step(opt)
        scaler.update()
        if (step+1)%100 == 0 or step+1 == steps:
            print('step', step+1, 'loss', round(loss.item(), 5), 'seconds', round(time.time()-tic, 1), flush=True)
        if save_every and (step+1)%save_every == 0:
            R.save(net, PATH)
    net.requires_grad_(False)
    R.save(net, PATH)


def refine(net, bank, steps, lr, clean, seed, teacher_weight=.35, domain_weight=.002, patch=48, count=12, save_every=500):
    """Fine-tune with a clean-input teacher and training-only blur classification."""
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    net.to(memory_format=torch.channels_last).requires_grad_(True)
    teacher = R.load().to(memory_format=torch.channels_last)
    head = torch.nn.Sequential(torch.nn.Conv2d(64, 24, 1), torch.nn.SiLU(),
                               torch.nn.Conv2d(24, 1, 1)).to(DEVICE)
    feature = []
    hook = net.model[1].sub[8].register_forward_hook(lambda module, args, out: feature.append(out))
    opt = torch.optim.Adam([{'params': net.parameters(), 'lr': lr},
                            {'params': head.parameters(), 'lr': .002}], foreach=True)
    scaler = torch.amp.GradScaler('cuda', init_scale=256.)
    lum = torch.tensor([.299,.587,.114],device=DEVICE).view(1,3,1,1)
    tic = time.time()
    for step in range(steps):
        decay = .12 + .88*.5*(1+np.cos(np.pi*step/steps))
        opt.param_groups[0]['lr'] = lr*decay
        opt.param_groups[1]['lr'] = .002*(.3+.7*decay)
        nb = max(1,min(count-1,rng.binomial(count, clean)))
        xb,yb = batch(bank,rng,patch,nb,1.)
        xs,ys = batch(bank,rng,patch,count-nb,0.)
        x,y = torch.cat((xb,xs)),torch.cat((yb,ys))
        with torch.autocast('cuda',dtype=torch.float16):
            reference = teacher(xb).float()[:,:,12:-12,12:-12]
        with torch.enable_grad(), torch.autocast('cuda',dtype=torch.float16):
            output = net(x).float()[:,:,12:-12,12:-12]
            err = output-y[:,:,12:-12,12:-12]
            def penalty(e):
                gray = (e*lum).sum(1)
                return .8*(gray.square().mean((1,2)) + .000016).sqrt() + .2*e.abs().mean((1,2,3))
            rec = penalty(err)
            fidelity = penalty(output[:nb]-reference)
            main = (rec.sum() + teacher_weight*(fidelity-rec[:nb]).sum())/count
            z = feature.pop()[:,:,3:-3,3:-3].float()
            norm = z.detach().square().mean((0,2,3),keepdim=True).add(.0025).rsqrt()
            score = F.adaptive_avg_pool2d(head(z*norm).float(),(2,2))
            labels = torch.ones_like(score)
            labels[:nb] = 0
            cls = F.binary_cross_entropy_with_logits(score, labels)
            loss = main + domain_weight*cls
            scaled = scaler.scale(loss)
        opt.zero_grad(set_to_none=True)
        scaled.backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        scaler.step(opt)
        scaler.update()
        if (step+1)%250==0 or step+1==steps:
            acc = ((score>0)==labels.bool()).float().mean()
            print('refine',step+1,'rec',round(main.item(),5),'domain acc',round(acc.item(),2),
                  'seconds',round(time.time()-tic,1),flush=True)
        if save_every and (step+1)%save_every==0:
            R.save(net, PATH)
    hook.remove()
    net.requires_grad_(False)
    R.save(net, PATH)



def balance_weights(net, bank):
    """Estimate each training scene's Y MSE in each input domain."""
    lum = torch.tensor([.299, .587, .114], device=DEVICE)[:, None, None]
    errors = []
    for hr, ordinary, source, _ in bank:
        truth = hr.float()/255
        scene_errors = []
        for image in (ordinary, source):
            x = image[None].float().contiguous(memory_format=torch.channels_last)/255
            with torch.autocast('cuda', dtype=torch.float16):
                out = net(x)[0].float()
            resid = ((out.clamp(0,1)-truth)*lum).sum(0)[4:-4,4:-4]
            scene_errors.append(resid.square().mean())
        errors.append(torch.stack(scene_errors))
    mse = torch.stack(errors).clamp_min(.00008)
    return (mse.median()/mse).clamp(.28,3.5)


def polish(net, bank, steps, seed):
    rng = np.random.RandomState(seed)
    net.to(memory_format=torch.channels_last)
    weight = balance_weights(net, bank)
    net.requires_grad_(True)
    teacher = R.load().to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(), lr=.000045, fused=True)
    scaler = torch.amp.GradScaler('cuda', init_scale=256.)
    lum = torch.tensor([.299,.587,.114],device=DEVICE).view(1,3,1,1)
    tic = time.time()
    for step in range(steps):
        opt.param_groups[0]['lr'] = .000045*(.08+.92*.5*(1+np.cos(np.pi*step/steps)))
        count, p = 12, 48
        nclean = max(1,min(count-1,rng.binomial(count,.26)))
        ids = []
        xb,yb = batch(bank,rng,p,nclean,1.,ids=ids,augmented=True)
        xs,ys = batch(bank,rng,p,count-nclean,0.,ids=ids,augmented=True)
        x,y = torch.cat((xb,xs)),torch.cat((yb,ys))
        dom = torch.arange(count,device=DEVICE)>=nclean
        w = weight[ids,dom.long()]
        with torch.autocast('cuda',dtype=torch.float16):
            target_bc = teacher(xb).float()[:,:,12:-12,12:-12]
        with torch.enable_grad(), torch.autocast('cuda',dtype=torch.float16):
            pred = net(x).float()[:,:,12:-12,12:-12]
            err = pred-y[:,:,12:-12,12:-12]
            mse = ((err*lum).sum(1)).square().mean((1,2))
            # Approximate a mean of per-scene log-MSEs without dividing by the
            # current patch's noisy residual. Preserve a robust RGB component.
            recon = .57*(w*mse/.065) + .30*(mse+.000025).sqrt() + .13*err.abs().mean((1,2,3))
            delta = pred[:nclean]-target_bc
            guard = (((delta*lum).sum(1)).square().mean((1,2))+.000016).sqrt()
            loss = (recon.sum()+.24*(guard-recon[:nclean]).sum())/count
            scaled = scaler.scale(loss)
        opt.zero_grad(set_to_none=True)
        scaled.backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        scaler.step(opt)
        scaler.update()
        if (step+1)%250==0 or step+1==steps:
            print('polish',step+1,'loss',round(loss.item(),5),'seconds',round(time.time()-tic,1),flush=True)
        if (step+1)%750==0:
            R.save(net, PATH)
    net.requires_grad_(False)
    R.save(net, PATH)



def whole_image_scores(networks):
    """Measure each image independently on bicubic, modeled and hard-edged inputs."""
    rows = [[] for _ in networks]
    for raw in R.fit_hr()[38:]:
        hr = raw[:raw.shape[0] // 8 * 8, :raw.shape[1] // 8 * 8]
        coarse = hr[::3, ::3]
        hard_edges = np.repeat(np.repeat(coarse, 3, 0), 3, 1)[:len(hr), :hr.shape[1]]
        examples = ((R.bicubic(hr), hr), (degrade(hr), hr),
                    (R.bicubic(hard_edges), hard_edges))
        for model, results in zip(networks, rows):
            values = []
            for lr, truth in examples:
                x = R.to_t(lr)[None].contiguous(memory_format=torch.channels_last)
                values.append(R.psnr_y(model(x)[0], R.to_t(truth)))
            results.append(values)
    return np.asarray(rows)


def directional_power(rgb):
    y = .299 * rgb[0] + .587 * rgb[1] + .114 * rgb[2]
    wy = torch.hann_window(y.shape[0], device=y.device)
    wx = torch.hann_window(y.shape[1], device=y.device)
    power = torch.fft.fft2((y - y.mean()) * wy[:, None] * wx[None, :]).abs().square()
    fy, fx = torch.meshgrid(torch.fft.fftfreq(len(y), device=y.device),
                            torch.fft.fftfreq(y.shape[1], device=y.device), indexing='ij')
    bands = [(fx, fy), (fy, fx)]
    return 10 * torch.stack([power[(a.abs() > .06) & (a.abs() < .12) & (b.abs() < .035)].mean()
                             for a, b in bands]).log10()


def verify_output(path=PATH):
    baseline = R.load().to(memory_format=torch.channels_last)
    edited = R.load().to(memory_format=torch.channels_last)
    saved = torch.load(path, weights_only=True, map_location='cpu')
    edited.load_state_dict(saved, strict=True)
    assert all(torch.isfinite(param).all().item() for param in edited.parameters())
    print('Verified', len(saved), 'state entries', flush=True)
    scores = whole_image_scores((baseline, edited))
    print('Whole-image dB, ordinary / modeled / hard-edge stress:', scores.mean(1), flush=True)
    print('Individual changes in dB:', np.round(scores[1] - scores[0], 3), flush=True)
    for name, images in [('target', R.targets()),
                         ('modeled', [degrade(h[:len(h)//8*8, :h.shape[1]//8*8])
                                      for h in R.fit_hr()[38:]])]:
        results = []
        for lr in images:
            y, x = (len(lr)-144)//2, (lr.shape[1]-144)//2
            observed = R.to_t(lr[y:y+144, x:x+144])
            before, after = [m(observed[None])[0].clamp(0, 1) for m in (baseline, edited)]
            cycles = [R.to_t(degrade(R.to_img(sr))) for sr in (before, after)]
            strength = directional_power(after) - directional_power(before)
            bias = (cycles[1] - observed).mean((1, 2)) * 255
            results.append([R.psnr_y(q, observed, 8) for q in cycles] + strength.tolist() + bias.tolist())
        print(name, 'cycle dB, horizontal/vertical lifts, RGB cycle bias:',
              np.mean(results, axis=0).round(3), flush=True)


JOINT = 'work/adapt_joint.pt'
REFINED = 'work/adapt_refined.pt'
DONE = 'work/adapt_complete.txt'


def main():
    """Run the next complete training phase within the GPU runner's time cap."""
    os.makedirs('submission', exist_ok=True)
    os.makedirs('work', exist_ok=True)
    if os.path.exists(DONE) and os.path.exists(PATH):
        print('Complete:', PATH, flush=True)
        return
    torch.manual_seed(831)
    net = R.load()
    bank = data()
    if not os.path.exists(JOINT):
        train(net, bank, 240, .00012, .35, 831, save_every=120)
        train(net, bank, 3200, .00011, .42, 832, save_every=800)
        R.save(net, JOINT)
        print('Joint training complete. Run adapt.py again.', flush=True)
        return
    if not os.path.exists(REFINED):
        net.load_state_dict(torch.load(JOINT, weights_only=True))
        refine(net, bank, 2400, .00008, .38, 833, patch=48, count=12, save_every=800)
        R.save(net, REFINED)
        print('Refinement complete. Run adapt.py again.', flush=True)
        return
    net.load_state_dict(torch.load(REFINED, weights_only=True))
    bank.extend(data(rescaled=True))
    polish(net, bank, 3500, 834)
    verify_output()
    with open(DONE, 'w') as state:
        state.write('Complete\n')
    print('Complete:', PATH, flush=True)


if __name__ == '__main__':
    main()
