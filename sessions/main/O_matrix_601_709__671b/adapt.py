"""Source-specific x4 adaptation. Run from the case directory on the GPU."""
import os
import time
from pathlib import Path
from functools import partial

import numpy as np
import torch
import resolve as R
from degrade import degrade, KERNEL, _apply, _make_kernel
import torch.nn.functional as F

def transform(a, code):
    if code & 1:
        a = a.transpose(1, 0, 2)
    if code & 2:
        a = a[:, ::-1]
    return a

def byte_tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to('cuda').permute(2, 0, 1)

def paired_views(hrs, forward_model=degrade):
    pairs = []
    for h in hrs:
        # The four rotations/reflections modulo central inversion span D4.
        b = byte_tensor(R.bicubic(h))
        for k in range(4):
            g = np.ascontiguousarray(transform(h, k))
            bc = b.transpose(1, 2) if k & 1 else b
            if k & 2:
                bc = bc.flip([2])
            pairs.append((byte_tensor(g), byte_tensor(forward_model(g)), bc))
    return pairs

def eval_cases(hrs, forward_model=degrade):
    cases = []
    for h in hrs:
        height, width = h.shape[:2]
        # Two independent regions for each of the twelve held-out scenes.
        for fy, fx in [(.28, .66), (.72, .34)]:
            side = 112
            y, x = int((height//4-side)*fy), int((width//4-side)*fx)
            v = h[4*y:4*(y+side), 4*x:4*(x+side)]
            cases.append((R.to_t(v), R.to_t(forward_model(v)), R.to_t(R.bicubic(v))))
    return cases

def evaluate(net, cases):
    scores = []
    for h, a, b in cases:
        out = net(torch.stack((a, b)).contiguous(memory_format=torch.channels_last))
        scores.append([R.psnr_y(o, h, border=32) for o in out])
    return np.array(scores).reshape(-1, 2, 2).mean(1)

def sample(pairs, rng, size, count, ordinary):
    xs, ys = [], []
    for j in range(count):
        h, src, bic = pairs[rng.randint(len(pairs))]
        l = bic if j < ordinary else src
        y = rng.randint(l.shape[1]-size+1)
        x = rng.randint(l.shape[2]-size+1)
        low = l[:, y:y+size, x:x+size]
        high = h[:, y*4:(y+size)*4, x*4:(x+size)*4]
        if rng.randint(2):
            low, high = low.flip([1, 2]), high.flip([1, 2])
        xs.append(low)
        ys.append(high)
    fmt = torch.channels_last
    return [torch.stack(z).to(dtype=torch.float32, memory_format=fmt).div_(255) for z in (xs, ys)]

def save_weights(net):
    path = 'submission/edited.pt'
    tmp = 'submission/next.pt'
    R.save(net, tmp)
    os.replace(tmp, path)

def train(stage=0, steps=1000, rate=1.3e-4, ordinary=2, batch=10, size=40, every=250, real_count=0, cycle_weight=0., input_kernel=None):
    torch.manual_seed(291 + stage)
    rng = np.random.RandomState(291 + stage)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    Path('submission').mkdir(exist_ok=True)
    hrs = [np.ascontiguousarray(h[:h.shape[0]//8*8, :h.shape[1]//8*8]) for h in R.fit_hr()]
    if input_kernel is None:
        input_kernel = KERNEL
        forward_model = degrade
    else:
        forward_model = partial(_apply, kernel=input_kernel)
    cases = eval_cases(hrs[38:], forward_model)
    pairs = paired_views(hrs[:38], forward_model)
    del hrs
    real = [byte_tensor(a) for a in R.targets()[:14]] if real_count else []
    kernel = torch.tensor(input_kernel, device='cuda')[None, None].expand(3, 1, -1, -1).contiguous()
    pad = (kernel.shape[-1]-4)//2
    reference = R.load().to(memory_format=torch.channels_last)
    net = R.load().to(memory_format=torch.channels_last)
    if stage:
        net.load_state_dict(torch.load('submission/edited.pt', map_location='cpu', weights_only=True))
    net.requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=rate, fused=True)
    base = evaluate(reference, cases)
    best = evaluate(net, cases) if stage else base.copy()
    best_gain = (best-base).mean(0)[0]
    print('base per held-out scene, source and bicubic',base.round(2).tolist(), flush=True)
    ema = [p.detach().clone() for p in net.parameters()]
    ps = list(net.parameters())
    ema_net = R.load().to(memory_format=torch.channels_last)
    ycoef = torch.tensor([.299, .587, .114], device='cuda')[None, :, None, None]
    start = time.monotonic()
    for step in range(1, steps+1):
        X, Y = sample(pairs, rng, size, batch, ordinary)
        # Linear exposure and black-level augmentation commutes with a unit-sum filter.
        if rng.uniform() < .7:
            gains = X.new_tensor(rng.uniform(.82, 1.04, (batch, 1, 1, 1)))
            offsets = X.new_tensor(rng.uniform(-.015, .035, (batch, 1, 1, 1)))
            X = (X*gains+offsets).clamp_(0, 1)
            Y = (Y*gains+offsets).clamp_(0, 1)
        if real_count:
            patches = []
            for j in range(real_count):
                a = real[rng.randint(len(real))]
                y = rng.randint(a.shape[1]-size+1)
                x = rng.randint(a.shape[2]-size+1)
                patches.append(a[:, y:y+size, x:x+size])
            X = torch.cat([X, torch.stack(patches).float()/255]).contiguous(memory_format=torch.channels_last)
        opt.param_groups[0]['lr'] = rate*(.12+.88*.5*(1+np.cos(np.pi*(step-1)/steps)))
        with torch.autocast('cuda', dtype=torch.float16):
            teacher = reference(X[:ordinary]).float()
        with torch.enable_grad(), torch.autocast('cuda', dtype=torch.float16):
            pred = net(X).float()
            err = (pred[:batch]-Y)[:, :, 12:-12, 12:-12]
            dy = (err*ycoef).sum(1)
            # RMS per patch reduces texture-outlier dominance in the PSNR objective.
            pixel = .62*(dy.square().mean((1,2))+.000025).sqrt() + .38*err.abs().mean((1,2,3))
            prior = (pred[:ordinary]-teacher)[:, :, 12:-12, 12:-12]
            distances = (prior.square().mean((1,2,3))+.000004).sqrt()
            if stage:
                # The original has most to lose on easy, high-PSNR ordinary inputs.
                teacher_err = (teacher-Y[:ordinary])[:, :, 12:-12, 12:-12]
                teacher_rmse = (teacher_err*ycoef).sum(1).square().mean((1,2)).sqrt()
                distances = distances*(.025/(teacher_rmse+.004)).clamp(.6, 2.5)
            anchor = distances.mean()
            loss = pixel.mean() + .6*ordinary/batch*anchor
            if cycle_weight:
                # Match the observed LR values only where the forward kernel is fully supported.
                values = pred[ordinary:].clamp(0., 1.)
                low = F.conv2d(values, kernel, padding=pad, stride=4, groups=3).float()
                mismatch = (low-X[ordinary:])[:, :, 5:-5, 5:-5]
                cost = (mismatch.square()+(.6/255)**2).sqrt().mean()
                loss = loss + cycle_weight*cost
            scaled = 256*loss
        opt.zero_grad(set_to_none=True)
        scaled.backward()
        torch._foreach_mul_([p.grad for p in ps], 1/256.)
        torch.nn.utils.clip_grad_norm_(ps, 1.)
        opt.step()
        torch._foreach_lerp_(ema, ps, 1/max(1, min(step, 50)))
        if step % every == 0 or step == steps:
            torch._foreach_copy_(list(ema_net.parameters()), ema)
            delta = evaluate(ema_net, cases)-base
            blend = 1.
            if delta.mean(0)[1] < -.78:
                # Check progressively smaller edits along the line to the original.
                for blend in (.90, .80, .70):
                    torch._foreach_copy_(list(ema_net.parameters()), list(reference.parameters()))
                    torch._foreach_lerp_(list(ema_net.parameters()), ema, blend)
                    delta = evaluate(ema_net, cases)-base
                    if delta.mean(0)[1] >= -.78:
                        break
            gain, clean = delta.mean(0)
            accept = clean >= -.78 and gain > best_gain
            if accept:
                save_weights(ema_net)
                best_gain = gain
            print('stage',stage,'step',step,'seconds',round(time.monotonic()-start,1),'delta',delta.mean(0).round(3),
                  'source by scene',delta[:,0].round(2),'bicubic by scene',delta[:,1].round(2),'saved',accept,'blend',blend,flush=True)
    if best_gain <= 0.:
        raise RuntimeError('No improved checkpoint met the bicubic validation margin.')
    ema_net.load_state_dict(torch.load('submission/edited.pt', map_location='cpu', weights_only=True))
    R.save(ema_net, 'submission/edited.pt')

def polish():
    rng = np.random.RandomState(672)
    torch.manual_seed(672)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    hrs = [np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()]
    cases = eval_cases(hrs[38:])
    pairs = paired_views(hrs[:38])
    model = R.load().to(memory_format=torch.channels_last)
    teacher = R.load().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    initial = evaluate(model, cases)
    ordinary_base = evaluate(teacher, cases)[:,1].mean()
    layer = model.model[10]
    original = [p.clone() for p in layer.parameters()]
    normal = [R._new(layer.in_channels,3) for _ in range(2)]
    saved = []
    def capture(m, inputs):
        saved.append(inputs[0])
    hook = layer.register_forward_pre_hook(capture)
    coefs = torch.tensor([.299,.587,.114],device='cuda')
    # Estimate one image's Gram, RHS and MSE before applying its PSNR weight.
    for i in range(38):
        for domain in (0,1):
            G, B = R._new(layer.in_channels,3)
            ss = G.new_zeros(())
            npoints = 0
            for k in range(8):
                h, s, b = pairs[4*i+(k%4)]
                l = b if domain else s
                side = 72
                y, x = rng.randint(l.shape[1]-side+1), rng.randint(l.shape[2]-side+1)
                low = l[:,y:y+side,x:x+side][None].float()/255.
                high = h[:,4*y:4*(y+side),4*x:4*(x+side)].float()/255.
                out = model(low)[0]
                z = saved.pop()[0].unfold(1,3,1).unfold(2,3,1)
                # Assemble only selected rows of im2col. Exclude padding and patch borders.
                rows = torch.randint(24,side*4-24,(1800,),device='cuda')
                cols = torch.randint(24,side*4-24,(1800,),device='cuda')
                feat = z[:,rows-1,cols-1].permute(1,0,2,3).reshape(len(rows),-1)
                feat = torch.cat((feat,torch.ones_like(feat[:,:1])),1)
                truth = high[:,rows,cols].T
                fit = out[:,rows,cols].T
                ss += ((truth-fit.clamp(0,1))@coefs).square().sum().double()
                npoints += len(rows)
                if domain:
                    ref = teacher(low)[0,:,rows,cols].T.clamp(0,1)
                    truth = .7*truth+.3*ref
                G += (feat.T@feat).double()
                B += (feat.T@(truth-fit)).double()
            scale = 1./(ss + npoints*(2./255)**2)
            normal[domain][0].add_(G*scale)
            normal[domain][1].add_(B*scale)
    hook.remove()
    best = initial[:,0].mean()
    best_params = [p.clone() for p in layer.parameters()]
    for clean_share in (.15,.35):
        G = (1-clean_share)*normal[0][0]+clean_share*normal[1][0]
        B = (1-clean_share)*normal[0][1]+clean_share*normal[1][1]
        for ridge in (.001,.008):
            sol = R._solve(G,B,ridge)
            for gain in (.5,1.):
                torch._foreach_copy_(list(layer.parameters()),original)
                R._add(layer,sol*gain)
                val = evaluate(model,cases).mean(0)
                accept = val[0]>best+.002 and val[1]>=ordinary_base-.78
                if accept:
                    best = val[0]
                    best_params = [p.clone() for p in layer.parameters()]
                print('readout',clean_share,ridge,gain,'source delta vs deep edit',round(val[0]-initial[:,0].mean(),4),
                      'bicubic delta vs original',round(val[1]-ordinary_base,4),'chosen',accept,flush=True)
    torch._foreach_copy_(list(layer.parameters()),best_params)
    R.save(model,'submission/edited.pt')

def finish():
    train(stage=1, steps=1400, rate=5e-5, ordinary=1, batch=10, size=52,
          every=350, real_count=1, cycle_weight=.10)
    polish()

def main():
    # The 4,200-step checkpoint used the initial resampling hypothesis.
    warm_kernel = _make_kernel(2.35, .8, 78., 'cubic')
    train(stage=0, steps=4200, rate=1.5e-4, ordinary=2, batch=10, size=44,
          every=350, real_count=1, cycle_weight=.15, input_kernel=warm_kernel)
    finish()

if __name__ == '__main__':
    main()
