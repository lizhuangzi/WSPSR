"""Run inside the GPU case folder with degrade.py available for import."""
import shutil
import math
import os
import time
import numpy as np
import torch
import resolve as R
from degrade import degrade


def to_byte_tensor(image):
    return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).cuda()


def forward(net, x):
    with torch.autocast('cuda', dtype=torch.float16):
        return net(x.contiguous(memory_format=torch.channels_last)).float()


def crop_pair(lr, hr, rng, side):
    row = rng.randint(lr.shape[1] - side + 1)
    col = rng.randint(lr.shape[2] - side + 1)
    return (lr[:, row:row + side, col:col + side],
            hr[:, 4*row:4*(row + side), 4*col:4*(col + side)])


def make_pairs(final_stage):
    train, validation = [], []
    crop_rng = np.random.RandomState(394)
    view_rng = np.random.RandomState(1087 if final_stage else 257)
    for index, original in enumerate(R.fit_hr()):
        variants = [original]
        if index < 38:
            for transpose in (True, False):
                row, col = view_rng.randint(0, 32, size=2)
                view = original[row:, col:]
                if transpose:
                    view = view.transpose(1, 0, 2)
                variants.append(view)
        for view in variants:
            h = np.ascontiguousarray(view[:view.shape[0]//8*8, :view.shape[1]//8*8])
            hr = to_byte_tensor(h)
            if final_stage:
                simulated = degrade(h)
            else:
                simulated = degrade(h, vertical_side=.126, horizontal_side=.018, rgb_sigma=6.2)
            source = to_byte_tensor(simulated)
            clean = to_byte_tensor(R.bicubic(h))
            if index < 38:
                train.append((hr, source, clean))
            else:
                state = crop_rng.get_state()
                for x in (source, clean):
                    crop_rng.set_state(state)
                    tiles = [crop_pair(x, hr, crop_rng, min(96, *x.shape[1:])) for _ in range(5)]
                    validation.append(tuple(torch.stack(v) for v in zip(*tiles)))
    return train, validation


def validate(net, samples):
    scores = []
    for x, h in samples:
        prediction = forward(net, x.float()/255)
        scores.append(np.mean([R.psnr_y(a, b.float()/255, border=24) for a, b in zip(prediction, h)]))
    return np.array(scores).reshape(-1, 2)


def train(final_stage=False):
    # Split the two stages across jobs to stay below the per-job time limit.
    steps = 4400 if final_stage else 4000
    side = 56 if final_stage else 48
    rate_max = 5e-5 if final_stage else 1e-4
    stage_one = 'work/first_stage.pt'
    os.makedirs('submission', exist_ok=True)
    torch.backends.cudnn.allow_tf32 = True
    net = R.load().to(memory_format=torch.channels_last)
    teacher = R.load().to(memory_format=torch.channels_last)
    average = R.load().to(memory_format=torch.channels_last)
    if final_stage:
        state = torch.load(stage_one, map_location='cpu', weights_only=True)
        net.load_state_dict(state)
        average.load_state_dict(state)
        del state
    data, held = make_pairs(final_stage)
    baseline = validate(teacher, held)
    print('baseline source, clean', baseline.mean(0), flush=True)

    weights = list(net.parameters())
    smooth_weights = list(average.parameters())
    net.requires_grad_(True)
    opt = torch.optim.Adam(weights, lr=rate_max, fused=True)
    rng = np.random.RandomState(1399 if final_stage else 721)
    best_gain = -np.inf
    if final_stage:
        incoming = (validate(average, held) - baseline).mean(0)
        print('incoming gains', incoming, flush=True)
        if incoming[1] > -.58:
            best_gain = incoming[0]
            R.save(average, 'submission/edited.pt')
    normal_clean_count = 2 if final_stage else 3
    clean_loss_threshold = -.42 if final_stage else -.48
    clean_count = normal_clean_count
    t0 = time.monotonic()
    for step in range(1, steps + 1):
        xs, ys = [], []
        for j in range(10):
            hr, source, clean = data[rng.randint(len(data))]
            x, y = crop_pair(clean if j < clean_count else source, hr, rng, side)
            for axis in (1, 2):
                if rng.rand() < .5:
                    x, y = x.flip([axis]), y.flip([axis])
            xs.append(x)
            ys.append(y)
        x = torch.stack(xs).float()/255
        y = torch.stack(ys).float()/255
        reference = forward(teacher, x[:clean_count])
        rate = .12 + .88*(1 + math.cos(math.pi*(step-1)/steps))/2
        opt.param_groups[0]['lr'] = rate_max * rate
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            pred = forward(net, x)
            err = (pred-y)[:, :, 16:-16, 16:-16]
            difficulty = err.detach().square().mean((1, 2, 3), keepdim=True).sqrt().clamp(.018, .16)
            lum = (err*err.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
            fit = ((err.abs() + .65*lum.square()/difficulty)/difficulty.sqrt()).mean()
            anchor = (pred[:clean_count]-reference)[:, :, 16:-16, 16:-16].abs().mean()
            ((fit + 1.5*anchor)*64).backward()
        torch._foreach_mul_([p.grad for p in weights if p.grad is not None], 1/64)
        torch.nn.utils.clip_grad_norm_(weights, 1.)
        opt.step()
        torch._foreach_lerp_(smooth_weights, weights, 1/min(step, 100))
        if step in (50, 200) or step % 400 == 0 or step == steps:
            delta = validate(average, held) - baseline
            source_gain, clean_gain = delta.mean(0)
            print('step', step, 'seconds', round(time.monotonic()-t0), 'gains', delta.mean(0),
                  'individual clean', np.round(delta[:, 1], 2), flush=True)
            if clean_gain > -.58 and source_gain > best_gain:
                R.save(average, 'submission/edited.pt')
                best_gain = source_gain
                print('saved', step, flush=True)
            clean_count = normal_clean_count + int(clean_gain < clean_loss_threshold)
    if not np.isfinite(best_gain):
        raise RuntimeError('No checkpoint met the clean validation criterion')


    if not final_stage:
        shutil.copyfile('submission/edited.pt', stage_one)


def boundary_ratio(rgb):
    weights = rgb.new_tensor([.299, .587, .114])[:, None, None]
    y = (rgb * weights).sum(0)[8:-8, 8:-8]
    dx = (y[:, 1:] - y[:, :-1]).abs()
    dy = (y[1:, :] - y[:-1, :]).abs()
    return float((dx[:, 7::8].mean() + dy[7::8, :].mean()) / (dx.mean() + dy.mean() + 1e-8))


def realcheck(net, label):
    rows = []
    for image in R.targets():
        height, width = image.shape[:2]
        row, col = (height-160)//16*8, (width-160)//16*8
        x = R.to_t(image[row:row+160, col:col+160])
        prediction = net(x[None].contiguous(memory_format=torch.channels_last))[0]
        sr = R.to_img(prediction)
        clean = R.to_t(R.bicubic(sr))
        reprojection = R.to_t(degrade(sr))
        weights = x.new_tensor([.299, .587, .114])[:, None, None]
        residual = ((reprojection-x)*weights).sum(0)[8:-8, 8:-8]
        cycle_db = float(-10*residual.square().mean().clamp_min(1e-12).log10())
        rows.append([cycle_db, boundary_ratio(x), boundary_ratio(clean), float((clean-x).mean()*255)])
    print('REAL', label, 'cycle dB / observed boundary / reconstructed boundary / mean RGB change',
          np.round(np.mean(rows, 0), 3), flush=True)


def whole_sr(net, x):
    size, margin = 144, 24
    channels, height, width = x.shape
    output = torch.empty(channels, 4*height, 4*width, device=x.device)
    for row in range(0, height, size):
        top, bottom = max(0, row-margin), min(height, row+size+margin)
        for col in range(0, width, size):
            left, right = max(0, col-margin), min(width, col+size+margin)
            tile = x[:, top:bottom, left:right]
            sr = net(tile[None].contiguous(memory_format=torch.channels_last))[0]
            h, w = min(height-row, size)*4, min(width-col, size)*4
            i, j = (row-top)*4, (col-left)*4
            output[:, 4*row:4*row+h, 4*col:4*col+w] = sr[:, i:i+h, j:j+w]
    return output


def fullcheck(base, edited):
    scores = []
    for hr in R.fit_hr()[38:]:
        hr = np.ascontiguousarray(hr[:hr.shape[0]//8*8, :hr.shape[1]//8*8])
        y = R.to_t(hr)
        row = []
        for lr in (degrade(hr), R.bicubic(hr)):
            x = R.to_t(lr)
            row.extend(R.psnr_y(whole_sr(net, x), y) for net in (base, edited))
        scores.append(row)
        print('full', len(scores), np.round(row, 3), flush=True)
    values = np.array(scores)
    print('full means [source base, edit, clean base, edit]', values.mean(0),
          'clean delta', np.round(values[:, 3]-values[:, 2], 3), flush=True)


def verify():
    base = R.load().to(memory_format=torch.channels_last)
    edited = R.load().to(memory_format=torch.channels_last)
    edited.load_state_dict(torch.load('submission/edited.pt', map_location='cpu', weights_only=True), strict=True)
    print('state parameters', sum(p.numel() for p in edited.parameters()),
          'finite', all(bool(p.isfinite().all()) for p in edited.parameters()), flush=True)
    realcheck(base, 'original')
    realcheck(edited, 'final')
    fullcheck(base, edited)


if __name__ == '__main__':
    final_stage = os.path.exists('work/first_stage.pt')
    if final_stage:
        R.compare(degrade, n=26)
    train(final_stage=final_stage)
    if final_stage:
        verify()
        os.remove('work/first_stage.pt')

