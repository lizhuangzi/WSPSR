"""Run with run_gpu.py repeatedly, once per training stage."""
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

# Stage boundaries reset Adam and preserve a validated exponential moving average.
STAGES = [(1900, 1.4e-4, 8, 40, 3), (2200, 9.0e-5, 8, 48, 2), (2200, 7.0e-5, 8, 56, 2), (2000, 4.5e-5, 8, 64, 2), (1800, 4.0e-5, 8, 64, 2)]
STATE = 'work/echo_stages.json'
OUTPUT = 'submission/edited.pt'


def warmup_degrade(hr):
    """Two exposures, displaced on the HR grid, sampled on the same x4 grid."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.as_tensor(np.ascontiguousarray(hr), device=device)
    x = x.permute(2, 0, 1)[None].float()
    # Mild optical smoothing ahead of sensor noise. A four-pixel footprint
    # performs most of the antialiasing at the output.
    k = torch.tensor([0.08, 0.84, 0.08], device=device)
    blur = (k[:, None] * k[None, :]).expand(3, 1, 3, 3).contiguous()
    x = F.conv2d(F.pad(x, (1, 1, 1, 1), mode='reflect'), blur, groups=3)
    rng = torch.Generator(device=device).manual_seed(173)
    x = (x + 2.8 * torch.randn(x.shape, device=device, generator=rng)).clamp(0, 255)
    # A feature in the weaker exposure appears left and up in the LR image.
    height, width = hr.shape[:2]
    extended = F.pad(x, (0, 5, 0, 3), mode='reflect')
    echo = extended[:, :, 3:3+height, 5:5+width]
    lr = F.avg_pool2d(0.7 * x + 0.3 * echo, kernel_size=4, stride=4)
    return lr[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()



def prepare(stage):
    forward = warmup_degrade if stage < 2 else degrade
    train, validation, alternate = [], [], []
    for i, original in enumerate(R.fit_hr()):
        h, w = original.shape[:2]
        hr = np.ascontiguousarray(original[:h//8*8, :w//8*8])
        if i < 40:
            # Mix orientations before applying the directional PSF.
            if stage % 2 == 1:
                hr = np.ascontiguousarray(hr[:, ::-1])
            clean = R.bicubic(hr)
            for turn in range(4):
                h0 = np.ascontiguousarray(np.rot90(hr, turn))
                clean_view = np.ascontiguousarray(np.rot90(clean, turn))
                if stage >= 3 and turn == 3:
                    scale = (0.72, 0.84, 0.94, 1.08)[i % 4]
                    size = tuple(8 * round(d * scale / 8) for d in h0.shape[:2])
                    resized = F.interpolate(R.to_t(h0)[None], size=size, mode='bicubic',
                                            align_corners=False, antialias=True)
                    h0 = R.to_img(resized[0])
                    clean_view = R.bicubic(h0)
                # Replay the earlier footprint on one fourth of source views in the robustness trial.
                simulate = warmup_degrade if stage == 4 and turn == i % 4 else forward
                entry = [h0, clean_view, simulate(h0)]
                train.append(tuple(torch.as_tensor(q, device='cuda').permute(2, 0, 1) for q in entry))
        else:
            entries, alternate_entries = [], []
            alternate_lr = warmup_degrade(hr) if stage == 4 else None
            clean, source = R.bicubic(hr), forward(hr)
            for a, b in [(0.27, 0.36), (0.72, 0.65)]:
                y, x = int(a*(len(clean)-128)), int(b*(clean.shape[1]-128))
                entries.append((R.to_t(hr[4*y:4*(y+128), 4*x:4*(x+128)]),
                                R.to_t(clean[y:y+128, x:x+128]), R.to_t(source[y:y+128, x:x+128])))
                if alternate_lr is not None:
                    alternate_entries.append((entries[-1][0], entries[-1][1], R.to_t(alternate_lr[y:y+128, x:x+128])))
            validation.append(entries)
            if alternate_entries:
                alternate.append(alternate_entries)
    return train, validation, alternate


def evaluate(net, validation):
    scores = []
    for crops in validation:
        both = []
        for hr, clean, source in crops:
            sr = net(torch.stack((clean, source)).contiguous(memory_format=torch.channels_last))
            both.append([R.psnr_y(z, hr) for z in sr])
        scores.append(np.mean(both, axis=0))
    return np.array(scores)


def target_check(net):
    a = R.targets()[0]
    sr = net(R.to_t(a)[None].contiguous(memory_format=torch.channels_last))[0]
    proxy = R.to_t(degrade(R.to_img(sr)))
    return R.psnr_y(proxy, R.to_t(a)), float((proxy - R.to_t(a)).abs().mean()*255)


def batch(data, rng, count, patch, nclean):
    xs, ys = [], []
    for j in range(count):
        h, c, s = data[rng.randint(len(data))]
        l = c if j < nclean else s
        y, x = rng.randint(l.shape[1]-patch+1), rng.randint(l.shape[2]-patch+1)
        a = l[:, y:y+patch, x:x+patch]
        b = h[:, 4*y:4*(y+patch), 4*x:4*(x+patch)]
        if j < nclean and rng.rand() < .5:
            a, b = a.flip((1, 2)), b.flip((1, 2))
        xs.append(a)
        ys.append(b)
    return [torch.stack(v).to(dtype=torch.float32, memory_format=torch.channels_last)/255 for v in (xs, ys)]


def run():
    os.makedirs('submission', exist_ok=True)
    hist = json.load(open(STATE)) if os.path.exists(STATE) else []
    stage = len(hist)
    if stage >= len(STAGES):
        print('Training stages complete.')
        return
    steps, rate, count, patch, nclean = STAGES[stage]
    rng = np.random.RandomState(1749 + stage)
    torch.manual_seed(813 + stage)
    torch.backends.cudnn.allow_tf32 = True
    net = R.load().to(memory_format=torch.channels_last)
    data, validation, alternate = prepare(stage)
    base = evaluate(net, validation)
    print('base clean, source', np.round(base.mean(0), 4), flush=True)
    if stage:
        net.load_state_dict(torch.load(OUTPUT, map_location='cpu', weights_only=True))
    else:
        print('original target cycle PSNR, RGB MAE', target_check(net), flush=True)
    same_model_prior = float((evaluate(net, validation)-base)[:,1].mean()) if stage >= 2 else None
    alternate_prior = evaluate(net, alternate)[:, 1].mean() if alternate else None
    if same_model_prior is not None:
        print('starting gain against current source model', same_model_prior, flush=True)
    teacher = R.load().to(memory_format=torch.channels_last) if stage >= 1 else None
    params = list(net.parameters())
    for p in params:
        p.requires_grad_(True)
    ema = [p.detach().clone() for p in params]
    opt = torch.optim.Adam(params, lr=rate, fused=True)
    start = time.time()
    w = torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    for step in range(1, steps+1):
        xs, ys = batch(data, rng, count, patch, nclean)
        opt.param_groups[0]['lr'] = rate*(.18+.82*.5*(1+math.cos(math.pi*(step-1)/steps)))
        if teacher is not None:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                clean_reference = teacher(xs[:nclean]).float()
        with torch.enable_grad():
            with torch.autocast('cuda', dtype=torch.float16):
                pred = net(xs)
            # Crop synthetic patch boundaries and equalize the influence of varied patch contrasts.
            e = (pred.float() - ys)[:,:,10:-10,10:-10]
            lum = (e*w).sum(1)
            rms = (lum.square().mean((1,2))+.000025).sqrt().mean()
            loss = .58*rms + .42*e.abs().mean()
            if teacher is not None:
                clean_error = (pred[:nclean].float() - clean_reference)[:, :, 10:-10, 10:-10]
                clean_luma = (clean_error*w).sum(1)
                loss = loss + .12*clean_error.abs().mean() + .08*(clean_luma.square().mean((1,2)) + 1.e-6).sqrt().mean()
            (loss*128).backward()
        torch._foreach_mul_([p.grad for p in params],1/128.)
        torch.nn.utils.clip_grad_norm_(params, .5)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch._foreach_lerp_(ema, [p.detach() for p in params], max(.015, 1/min(step,64)))
        if step==60 and stage==0 and not os.path.isfile(OUTPUT):
            R.save(net, OUTPUT)
        if step%200==0 or step in (20,steps):
            print('stage',stage,'step',step,'loss',round(float(loss),5),'seconds',round(time.time()-start,1),flush=True)
    for p,v in zip(params,ema):
        p.copy_(v)
        p.requires_grad_(False)
    result = evaluate(net,validation)
    delta = result-base
    print('PSNR individual deltas [clean, source]', np.round(delta,3).tolist())
    print('PSNR absolute means',result.mean(0),'delta means',delta.mean(0))
    print('edited target cycle PSNR, RGB MAE', target_check(net))
    prior = max([r['gain'] for r in hist if r['selected']]+[-1.e6])
    if stage == 2:
        prior = same_model_prior
    elif stage > 2:
        prior = max([r['gain'] for r in hist[2:] if r['selected']] + [-1.e6])
    chosen = bool(delta[:,0].mean()>-.72 and delta[:,1].mean()>prior)
    if alternate:
        alt_change = float(evaluate(net, alternate)[:, 1].mean() - alternate_prior)
        nominal_change = float(delta[:, 1].mean() - same_model_prior)
        chosen = bool(delta[:, 0].mean() > -.60 and nominal_change > -.18 and
                      .65 * nominal_change + .35 * alt_change > .025)
        print('robustness trial changes: nominal, alternative', nominal_change, alt_change, flush=True)
    if chosen:
        R.save(net,OUTPUT)
    elif not stage:
        # Guarantee a conservative initial edit using linear interpolation.
        original = R.load()
        for p,q in zip(net.parameters(),original.parameters()):
            p.lerp_(q,.6)
        result = evaluate(net,validation)
        delta = result-base
        R.save(net,OUTPUT)
        chosen = True
        print('initial interpolation delta',delta.mean(0))
    hist.append(dict(stage=stage, selected=chosen, gain=delta.mean(0)[1], clean=delta.mean(0)[0]))
    with open(STATE,'w') as f:
        json.dump(hist,f)
    print('selection',hist[-1],flush=True)


if __name__ == '__main__':
    run()






