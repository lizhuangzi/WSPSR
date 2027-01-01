"""Run this file successively through run_gpu.py. Each invocation completes one stage."""
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import resolve as R
from degrade import KERNEL, degrade, _make_kernel, _sample

# The first two stages used this initial fit before the independent optical check.
PILOT_KERNEL = _make_kernel([(.73, -.75, 0., 1.05, .96, .38),
                             (.27, 3.85, 3.6, .80, .72, .22)])

# steps, LR patch side, batch size, clean examples, peak Adam rate
STAGES = [(1000, 40, 12, 3, 1.2e-4), (1800, 48, 12, 3, 7e-5),
          (1700, 48, 12, 3, 8e-5), (2100, 56, 12, 2, 5.5e-5),
          (1900, 64, 10, 2, 4e-5), (1900, 64, 12, 2, 3e-5),
          (1000, 64, 12, 1, 2.3e-5)]
PROGRESS = "work/adapt-progress.json"
SUBMISSION = "submission/edited.pt"
LATEST = "work/adapt-latest.pt"
DEVICE = "cuda"


def gpu_bytes(im):
    return torch.from_numpy(np.ascontiguousarray(im)).to(DEVICE).permute(2, 0, 1)


def transform(a, view):
    if view & 1:
        a = a.swapaxes(0, 1)
    if view & 2:
        a = a[::-1]
    if view & 4:
        a = a[:, ::-1]
    return a


def contour_view(hr, image_id, stage, variant):
    # Derive line art from level contours of each generic scene.
    x = R.to_t(hr)
    y = (.299*x[0]+.587*x[1]+.114*x[2])[None,None]
    smooth = [7,11,15][(image_id+stage+variant)%3]
    pad = smooth//2
    y = F.avg_pool2d(F.pad(y,[pad]*4,mode="reflect"),smooth,stride=1)
    bins = 4+(image_id+3*variant+stage)%5
    regions = (y*bins + ((image_id+variant)%3)/3).floor()
    marks = (F.max_pool2d(regions,3,1,1)>regions).float()
    width = [1,1,3,5,7][(image_id+stage+2*variant)%5]
    marks = F.max_pool2d(marks,width,1,width//2)[0,0]
    tint = x.mean((1,2))[:,None,None]
    paper = .95 if variant==0 else (.78+.20*tint)
    ink = .05 if variant==0 else (.03+.20*tint)
    if (image_id+stage)%7 == 0:
        paper,ink=ink,paper
    return R.to_img((paper*(1-marks)+ink*marks).expand(3,-1,-1))


def loss_hr(sr, hr):
    d = sr - hr
    lum = d[:, 0] * .299 + d[:, 1] * .587 + d[:, 2] * .114
    return (.45 * d.abs().mean() + .25 * lum.abs().mean()
            + .30 * (lum.square().mean((1, 2)) + 1e-6).sqrt().mean())


def psnr_error(out, target):
    delta = (out.clamp(0, 1).mul(255).round() / 255 - target)
    y = delta[:, 0]*65.481 + delta[:, 1]*128.553 + delta[:, 2]*24.966
    return y.square().mean((1, 2))


def validation_sets(hrs, camera=degrade):
    result = []
    for hr in hrs:
        lr = [camera(hr), R.bicubic(hr)]
        h, w = lr[0].shape[:2]
        coords = [(int((h-104)*fy), int((w-104)*fx))
                  for fy, fx in [(.22, .17), (.5, .52), (.77, .84)]]
        xs = [torch.stack([gpu_bytes(a[y:y+104, x:x+104]) for y,x in coords]).float()/255 for a in lr]
        ys = torch.stack([gpu_bytes(hr[4*y:4*(y+104), 4*x:4*(x+104)]) for y,x in coords]).float()/255
        result.append((xs, ys))
    return result


@torch.no_grad()
def validate(net, cases, hook_cache=None):
    scores = []
    for xs, ys in cases:
        parts = []
        for x in xs:
            with torch.autocast("cuda", dtype=torch.float16):
                sr = net(x.contiguous(memory_format=torch.channels_last)).float()
            e = psnr_error(sr[:, :, 32:-32, 32:-32], ys[:, :, 32:-32, 32:-32]).mean()
            parts.append(float(10 * torch.log10(255**2 / e)))
        scores.append(parts)
    if hook_cache is not None:
        hook_cache.clear()
    return np.array(scores)


@torch.no_grad()
def polish(prog):
    """Fit a small common RGB correction in the original output convolution."""
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.RandomState(263)
    hrs = [np.ascontiguousarray(h[:h.shape[0]//8*8, :h.shape[1]//8*8]) for h in R.fit_hr()]
    val = validation_sets(hrs[38:])
    net = R.load().to(memory_format=torch.channels_last)
    original_scores = validate(net,val)
    net.load_state_dict(torch.load(SUBMISSION, map_location="cpu", weights_only=True))
    start_scores = validate(net,val)
    conv = net.model[10]
    initial_w, initial_b = conv.weight.detach().clone(), conv.bias.detach().clone()
    captured = {}
    hook = conv.register_forward_pre_hook(lambda m,args: captured.update(z=args[0]))
    width = conv.in_channels*9 + 1
    grams = torch.zeros(2,width,width,device=DEVICE,dtype=torch.float64)
    cross = torch.zeros(2,width,1,device=DEVICE,dtype=torch.float64)
    weights = torch.tensor([.299,.587,.114],device=DEVICE)[None,:,None,None]
    for i,hr in enumerate(hrs[:38]):
        for domain in (0,1):
            view = transform(hr, (3*i+1)%8)
            camera = degrade if domain==0 else R.bicubic
            lr, high = gpu_bytes(camera(view)), gpu_bytes(view)
            moments = torch.zeros_like(grams[0])
            rhs = torch.zeros_like(cross[0])
            mse = torch.zeros((),device=DEVICE)
            count = 0
            for repetition in range(2):
                coords = [(rng.randint(lr.shape[1]-48+1),rng.randint(lr.shape[2]-48+1)) for _ in range(6)]
                x = torch.stack([lr[:,y:y+48,j:j+48] for y,j in coords]).float()/255
                target = torch.stack([high[:,4*y:4*(y+48),4*j:4*(j+48)] for y,j in coords]).float()/255
                out = net(x.contiguous(memory_format=torch.channels_last))
                features = captured.pop("z")
                oy,ox = rng.randint(4,size=2)
                tiles = features[:,:,11+oy:-11,11+ox:-11]
                ny,nx = [(length-3)//4+1 for length in tiles.shape[2:]]
                design = F.unfold(tiles,3,stride=4).transpose(1,2).reshape(-1,width-1)
                design = torch.cat([design,torch.ones(len(design),1,device=DEVICE)],dim=1)
                sy,sx = slice(12+oy,12+oy+4*ny,4),slice(12+ox,12+ox+4*nx,4)
                pred,gt = out[:,:,sy,sx],target[:,:,sy,sx]
                residual = ((gt-pred.clamp(0,1))*weights).sum(1).reshape(-1,1)
                active = (((pred>0)&(pred<1))*weights).sum(1).reshape(-1,1)
                design *= active
                moments += (design.T @ design).double()
                rhs += (design.T @ residual).double()
                mse += residual.square().sum()
                count += len(design)
            # Approximate the gradient of a mean of per-scene log MSEs.
            scale = float(mse.clamp_min(count*(1.5/255)**2))
            grams[domain] += moments/scale
            cross[domain] += rhs/scale
    hook.remove()
    best = float((start_scores-original_scores).mean(0)[0])
    selected = None
    g = grams[0]+.55*grams[1]
    b = cross[0]+.28*cross[1]
    for ridge in (2e-4,1e-3):
        solution = R._solve(g,b,ridge).float().flatten()
        for gain in (.5,1.):
            conv.weight.copy_(initial_w+gain*solution[:-1].reshape(1,conv.in_channels,3,3))
            conv.bias.copy_(initial_b+gain*solution[-1])
            scores=validate(net,val)
            d=scores-original_scores
            source,clean=d.mean(0)
            print("output solve",ridge,gain,"validation changes",d.mean(0),flush=True)
            if (source>best+.003 and clean>=-.68 and np.quantile(d[:,1],.1)>=-1.45
                    and (scores-start_scores).mean(0)[1]>=-.1):
                R.save(net,SUBMISSION)
                best=float(source)
                selected=[ridge,gain]
    prog["output_solve"] = selected
    prog["best"] = best
    prog["polished"] = True
    with open(PROGRESS,"w") as f:
        json.dump(prog,f)
    print("final selection",prog,flush=True)


def main():
    prog = {"stage": 0, "best": -100.}
    if os.path.exists(PROGRESS):
        with open(PROGRESS) as f:
            prog = json.load(f)
    stage = prog["stage"]
    if stage == len(STAGES):
        if not prog.get("polished"):
            polish(prog)
        else:
            print("All training stages are complete.")
        return
    steps, side, batch, clean, rate = STAGES[stage]
    seed = 831 + stage
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    hrs = [np.ascontiguousarray(h[:h.shape[0]//8*8, :h.shape[1]//8*8]) for h in R.fit_hr()]
    kernel = PILOT_KERNEL if stage < 2 else KERNEL
    camera = (lambda a: _sample(a, PILOT_KERNEL)) if stage < 2 else degrade
    if stage == 2:
        # Scores on the revised validation camera have a new baseline.
        prog["best"] = -100.
    val = validation_sets(hrs[38:], camera)
    teacher = R.load().to(memory_format=torch.channels_last)
    net = R.load().to(memory_format=torch.channels_last)
    if stage:
        net.load_state_dict(torch.load(LATEST, map_location="cpu", weights_only=True))
    base = validate(teacher, val)
    views, bic = [], []
    line_src, line_bic = [], []
    for image_id, hr in enumerate(hrs[:38]):
        # Transform the HR scene first to keep the camera direction fixed.
        bic.append((gpu_bytes(R.bicubic(hr)), gpu_bytes(hr)))
        if stage >= 4:
            for variant in range(2):
                line_hr = contour_view(hr,image_id,stage,variant)
                line_tensor = gpu_bytes(line_hr)
                line_src.append((gpu_bytes(camera(line_hr)),line_tensor))
                line_bic.append((gpu_bytes(R.bicubic(line_hr)),line_tensor))
        for d in range(8):
            a = transform(hr, d)
            if stage >= 2:
                oy = (image_id + 3*d + stage) % 4
                ox = (2*image_id + d + stage//2) % 4
                h = (a.shape[0]-oy)//8*8
                w = (a.shape[1]-ox)//8*8
                a = a[oy:oy+h, ox:ox+w]
            views.append((gpu_bytes(camera(a)), gpu_bytes(a)))
    real = [gpu_bytes(a) for a in R.targets()]
    del hrs
    for p in net.parameters():
        p.requires_grad_(True)
    # During training this readout rewards source information in the native trunk.
    head = torch.nn.Conv2d(64, 1, 1).cuda()
    tap = {}
    handle = net.model[1].sub[10].register_forward_hook(lambda m, args, z: tap.update(z=z))
    groups = [{"params":net.parameters()}, {"params":head.parameters()}]
    opt = torch.optim.Adam(groups, lr=rate, foreach=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=256)
    k = torch.as_tensor(kernel, device=DEVICE)[None, None]
    tic = time.monotonic()
    parameters = list(net.parameters())
    averaged = [p.detach().clone() for p in parameters] if stage == 6 else []
    metrics = []
    image_errors = torch.full((76,), 3*.0016, device=DEVICE)
    image_counts = torch.full((76,), 3., device=DEVICE)
    for step in range(1, steps+1):
        use_real = step % 2 == 0
        nsrc = batch-clean-int(use_real)
        xx, yy, source_ids = [], [], []
        for j in range(batch-int(use_real)):
            source = j < nsrc
            pool = views if source else bic
            line_example = stage >= 4 and rng.rand() < (.025 if source else .22)
            if line_example:
                pool = line_src if source else line_bic
            pair_id = rng.randint(len(pool))
            l, h = pool[pair_id]
            if source:
                source_ids.append(38+pair_id//2 if line_example else pair_id//8)
            y, x = rng.randint(l.shape[1]-side+1), rng.randint(l.shape[2]-side+1)
            a = l[:,y:y+side,x:x+side]
            b = h[:,4*y:4*(y+side),4*x:4*(x+side)]
            if not source:
                if rng.rand()<.5:
                    a, b = a.transpose(1,2), b.transpose(1,2)
                dims = [axis for axis in (1,2) if rng.rand()<.5]
                if dims:
                    a, b = a.flip(dims), b.flip(dims)
            xx.append(a)
            yy.append(b)
        if use_real:
            a = real[rng.randint(len(real))]
            y, x = rng.randint(a.shape[1]-side+1), rng.randint(a.shape[2]-side+1)
            xx.append(a[:,y:y+side,x:x+side])
        X = (torch.stack(xx).float()/255).contiguous(memory_format=torch.channels_last)
        H = torch.stack(yy).float()/255
        clean_slice = slice(nsrc, nsrc+clean)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            teacher_out = teacher(X[clean_slice]).float()
        with torch.enable_grad(), torch.autocast("cuda", dtype=torch.float16):
            out = net(X).float()
            domain = head(tap.pop("z"))[:, :, 4:-4, 4:-4].float()
        with torch.enable_grad():
            domain_targets = torch.full_like(domain, .96)
            domain_targets[clean_slice] = .04
            if stage < 2:
                classification = F.binary_cross_entropy_with_logits(domain, domain_targets)
            else:
                pooled = F.avg_pool2d(domain, 12, stride=8)
                labels = domain_targets[:, :, :1, :1].expand_as(pooled)
                ce = F.binary_cross_entropy_with_logits(pooled, labels, reduction="none")
                src_ce = torch.cat([ce[:nsrc], ce[-1:]]) if use_real else ce[:nsrc]
                classification = (src_ce.mean() + ce[clean_slice].mean())*.5
            # Ignore patch seams in supervision. The source camera operates in RGB code space.
            inner = out[:, :, 12:-12, 12:-12]
            truth = H[:, :, 12:-12, 12:-12]
            sr_loss = loss_hr(inner[:nsrc], truth[:nsrc])
            if stage >= 5:
                delta = inner[:nsrc]-truth[:nsrc]
                dy = .299*delta[:,0]+.587*delta[:,1]+.114*delta[:,2]
                ms = dy.square().mean((1,2))
                ids = torch.tensor(source_ids,device=DEVICE)
                image_errors.index_add_(0,ids,ms.detach())
                image_counts.index_add_(0,ids,torch.ones_like(ms))
                ref = image_errors/image_counts
                emphasis = (ref[:38].median()/ref[ids].clamp_min(1e-5)).sqrt().clamp(.4,2.5)
                sr_loss = .65*sr_loss + .35*((ms+1e-6).sqrt()*emphasis).mean()
            anchor = (inner[clean_slice]-teacher_out[:,:,12:-12,12:-12]).abs().mean()
            bc_loss = loss_hr(inner[clean_slice], truth[clean_slice])
            source_pred = torch.cat([out[:nsrc], out[-1:]]) if use_real else out[:nsrc]
            observations = torch.cat([X[:nsrc], X[-1:]]) if use_real else X[:nsrc]
            predicted = F.conv2d(F.pad(source_pred.reshape(-1,1,4*side,4*side),[7]*4,mode="reflect"),k,stride=4)
            cycle = (predicted.reshape(-1,3,side,side)-observations)[:,:,3:-3,3:-3].abs().mean()
            if stage == 6:
                loss = .88*sr_loss + .075*bc_loss + .09*anchor + .06*cycle + .0014*classification
            elif stage >= 3:
                loss = .76*sr_loss + .14*bc_loss + .16*anchor + .065*cycle + .0014*classification
            else:
                loss = .68*sr_loss + .16*bc_loss + .21*anchor + .09*cycle + .0014*classification
        warm = min(1., step/45)
        frac = (step-1)/steps
        for g in opt.param_groups:
            g["lr"] = rate*warm*(.12+.88*.5*(1+math.cos(math.pi*frac)))
        if stage >= 2:
            opt.param_groups[1]["lr"] *= 8
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scaler.step(opt)
        scaler.update()
        if averaged:
            torch._foreach_lerp_(averaged, parameters, .008)
        metrics.append(torch.stack([sr_loss.detach(),anchor.detach(),cycle.detach(),classification.detach()]))
        if step % 200 == 0 or step == steps:
            print("stage",stage+1,"step",step,"losses",torch.stack(metrics).mean(0).tolist(),
                  "seconds",round(time.monotonic()-tic,1),flush=True)
            metrics.clear()
        if step in {min(300,steps), steps//2, steps}:
            score = validate(net, val, tap)
            delta = score-base
            source_gain, clean_gain = delta.mean(0)
            # Leave a margin to the 1 dB external-test limit.
            eligible = clean_gain >= -.68 and np.quantile(delta[:,1], .1) >= -1.45
            print("validation means",score.mean(0),"gains",delta.mean(0),"clean per image",
                  np.round(delta[:,1],3),"eligible",eligible,flush=True)
            if eligible and source_gain > prog["best"]:
                R.save(net, SUBMISSION)
                prog["best"] = float(source_gain)
                prog["picked"] = [stage+1,step]
    if averaged:
        for parameter, average in zip(parameters, averaged):
            parameter.copy_(average)
        d = validate(net,val,tap)-base
        print("averaged gains",d.mean(0),"clean per image",np.round(d[:,1],3),flush=True)
        if d[:,0].mean()>prog["best"] and d[:,1].mean()>=-.68 and np.quantile(d[:,1],.1)>=-1.45:
            R.save(net,SUBMISSION)
            prog["best"] = float(d[:,0].mean())
            prog["picked"] = [stage+1,steps,"averaged"]
    handle.remove()
    R.save(net,LATEST)
    prog["stage"] += 1
    with open(PROGRESS, "w") as f:
        json.dump(prog,f)
    print("checkpoint",prog,flush=True)


if __name__ == "__main__":
    main()
