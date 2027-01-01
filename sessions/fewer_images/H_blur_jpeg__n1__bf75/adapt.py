"""Run repeatedly with run_gpu.py, one scheduled training stage per invocation."""
import json
import math
import os
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

import resolve as R
from degrade import degrade


# (updates, LR patch width, batch size, peak rate, fraction of clean patches)
SCHEDULE = [
    (600, 40, 10, 1.2e-4, .30),
    (3000, 40, 12, 1.15e-4, .33),
    (2100, 48, 12, 1.5e-4, 1/6),
    (2050, 52, 12, 1.25e-4, 1/6),
    (2200, 56, 10, 1.e-4, .20),
    (2300, 64, 10, 1.3e-4, .20),
    (1350, 56, 12, 1.15e-4, 0.),
]
PROGRESS = "work/adapt_progress.json"
OUTPUT = "submission/edited.pt"


def tensor8(image):
    return torch.from_numpy(np.ascontiguousarray(image)).cuda().permute(2, 0, 1)


def make_bank(images, seed, vary_colors=False):
    rng = np.random.RandomState(seed)
    bank = []
    for image in images:
        image = np.rot90(image, rng.randint(4))
        if rng.rand() < .5:
            image = image[:, ::-1]
        scale = rng.choice([1., 1., 1., .85, .70])
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        top, left = rng.randint(0, 64, size=2)
        image = image[top:, left:]
        image = np.ascontiguousarray(image[:image.shape[0] // 8 * 8, :image.shape[1] // 8 * 8])
        if vary_colors and rng.rand() < .60:
            level = np.arange(256, dtype=np.float32)[:,None] / 255
            gain = rng.uniform(.9, 1.1) * rng.uniform(.94, 1.06, (1,3))
            lut = 255 * (level ** rng.uniform(.85, 1.18)) * gain + rng.uniform(-6, 6)
            table = np.clip(np.rint(lut),0,255).astype(np.uint8).reshape(256,1,3)
            image = cv2.LUT(image, table)
        bank.append((tensor8(image), tensor8(degrade(image)), tensor8(R.bicubic(image))))
    return bank


def batch_from(bank, rng, batch, side, clean_fraction):
    xs, ys, ids, clean_patches = [], [], [], []
    clean = round(batch * clean_fraction)
    for index in range(batch):
        scene = rng.randint(len(bank))
        ids.append(scene + (len(bank) if index < clean else 0))
        hr, source, ordinary = bank[scene]
        lr = ordinary if index < clean else source
        y = rng.randint(0, lr.shape[1]-side+1)
        x = rng.randint(0, lr.shape[2]-side+1)
        clean_patches.append(ordinary[:, y:y+side, x:x+side])
        xs.append(lr[:, y:y+side, x:x+side])
        ys.append(hr[:, 4*y:4*(y+side), 4*x:4*(x+side)])
    def stack(patches):
        return torch.stack(patches).to(dtype=torch.float32, memory_format=torch.channels_last) / 255
    return stack(xs), stack(ys), torch.tensor(ids,device=R.DEV), stack(clean_patches)


def validation_set(images, distributed=False):
    pairs = []
    for h in images:
        h = h[:h.shape[0] // 8 * 8, :h.shape[1] // 8 * 8]
        # Two 128-pixel LR windows at fixed, separated locations in each scene.
        lrs = (tensor8(degrade(h)), tensor8(R.bicubic(h)))
        h = tensor8(h)
        positions = ((.3, .25), (.7, .75))
        side = 128
        if distributed:
            positions = [(y,x) for y in (.04,.5,.96) for x in (.04,.5,.96)]
            side = 112
        for fy, fx in positions:
            y, x = int(fy*(lrs[0].shape[1]-side)), int(fx*(lrs[0].shape[2]-side))
            target = h[:, 4*y:4*(y+side), 4*x:4*(x+side)].float()/255
            pairs.append((target, [l[:,y:y+side,x:x+side].float()/255 for l in lrs]))
    return pairs


def evaluate(model, pairs, distributed=False):
    scores = []
    for hr, inputs in pairs:
        with torch.autocast("cuda", dtype=torch.float16):
            outputs = model(torch.stack(inputs).contiguous(memory_format=torch.channels_last))
        scores.append([R.psnr_y(output.float(), hr, border=32) for output in outputs])
    if distributed:
        patch_mse = 10**(-np.array(scores).reshape(-1,9,2)/10)
        return -10*np.log10(patch_mse.mean(1))
    return np.array(scores).reshape(-1, 2, 2).mean(1)


def criterion(output, target, luma):
    # Remove the artificial context boundary. Measure luminance error per patch.
    err = (output.float() - target)[:, :, 16:-16, 16:-16]
    dy = (err * luma).sum(1)
    rms = (dy.square().mean((1,2)) + 1e-6).sqrt()
    rgb = (err.square() + 1e-6).sqrt().mean((1,2,3))
    return ((.76*rms + .24*rgb) / (rms.detach()+.016).sqrt()).mean()


def scene_loss(output, target, luma, ids, variances):
    err = (output.float()-target)[:,:,24:-24,24:-24]
    y_mse = (err*luma).sum(1).square().mean((1,2))
    rgb_mse = err.square().mean((1,2,3))
    with torch.no_grad():
        counts = torch.zeros_like(variances).index_add_(0,ids,torch.ones_like(y_mse))
        sums = torch.zeros_like(variances).index_add_(0,ids,y_mse.detach())
        variances.lerp_(sums/counts.clamp_min(1), .06*(counts>0).float())
        weight = .46/(variances[ids]+.00028).pow(.75)
    # Pool part of the squared-error objective at the scene level. Keep a
    # patchwise term to prevent rare very hard patches from dominating updates.
    pixel_loss = ((.86*y_mse+.14*rgb_mse)*weight).mean()
    return .65*pixel_loss + .35*criterion(output,target,luma)


def constrained_loss(sr, target, teacher_clean, nclean, luma, scene_ids, variances, running_drop):
    source = scene_loss(sr[nclean:],target[nclean:],luma,scene_ids[nclean:],variances)
    pred = sr[:nclean].float().clamp(0,1)
    gt = target[:nclean]
    def patch_error(value):
        dy = ((value-gt)*luma)[:,:,24:-24,24:-24].sum(1)
        return dy.square().mean((1,2))
    error, original = patch_error(pred), patch_error(teacher_clean)
    with torch.no_grad():
        drop = (10*torch.log10((error+2e-6)/(original+2e-6))).mean()
        running_drop.lerp_(drop,.02)
        strength = (running_drop-.50).exp().clamp(.5,4.)
    # Spend part of the allowed clean PSNR drop on ambiguous patches. The
    # multiplier increases if the rolling clean loss crosses half a decibel.
    excess = (error - 1.10*original).clamp_min(0)
    penalty = (.60*excess/(original+.00024).pow(.75)).mean()
    color_anchor = (pred-teacher_clean).abs().mean()
    fraction = nclean/len(sr)
    return (1-fraction)*source + fraction*strength*(penalty+.30*color_anchor)


def infer(model, image):
    """Render a full image in float32, sharing 24 LR pixels of context on each side."""
    x = R.to_t(image)[None].contiguous(memory_format=torch.channels_last)
    h,w = image.shape[:2]
    out = torch.empty((3,4*h,4*w),device=R.DEV)
    for top in range(0,h,176):
        for left in range(0,w,176):
            bottom,right = min(top+176,h),min(left+176,w)
            y,x0 = max(0,top-24),max(0,left-24)
            patch = x[:,:,y:bottom+24,x0:right+24]
            value = model(patch)[0]
            out[:,4*top:4*bottom,4*left:4*right] = value[:,4*(top-y):4*(bottom-y),4*(left-x0):4*(right-x0)]
    return R.to_img(out)


def select_full():
    """Confirm the source/clean tradeoff on all pixels of the six selection images."""
    cases = []
    for h in R.fit_hr()[40:46]:
        h = h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        cases.append((R.to_t(h),degrade(h),R.bicubic(h)))
    model = R.load().to(memory_format=torch.channels_last)
    def scores():
        return np.array([[R.psnr_y(R.to_t(infer(model,lr)),hr) for lr in (source,clean)]
                         for hr,source,clean in cases])
    def read(path):
        return torch.load(path,map_location="cpu",weights_only=True)
    base = scores()
    candidates = [("before source-only training",read("work/before_source_only.pt")),
                  ("before head fit",read("work/before_head_fit.pt")),
                  ("after head fit",read(OUTPUT))]
    first, last = candidates[0][1], candidates[-1][1]
    candidates.append(("midway between first and last",
                       {k: torch.lerp(first[k],last[k],.5) if first[k].is_floating_point() else last[k] for k in first}))
    best = 0.
    chosen = "original"
    best_state = None
    for name,state in candidates:
        model.load_state_dict(state)
        gain = scores()-base
        print("full candidate",name,"mean gains",gain.mean(0),"clean by scene",gain[:,1].round(3),flush=True)
        if gain[:,1].mean()>=-.70 and gain[:,0].mean()>best:
            best,chosen,best_state=gain[:,0].mean(),name,state
    if best_state is None:
        model=R.load()
    else:
        model.load_state_dict(best_state)
    R.save(model,OUTPUT)
    print("full selection",chosen,flush=True)
    os.remove("work/before_source_only.pt")
    os.remove("work/before_head_fit.pt")


def calibrate():
    """Fit a small luminance-only update to the existing 3-by-3 output layer."""
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.RandomState(7815)
    model = R.load().to(memory_format=torch.channels_last)
    images = R.fit_hr()
    checks = validation_set(images[40:46], distributed=True)
    reference = evaluate(model,checks,True)
    model.load_state_dict(torch.load(OUTPUT,map_location="cpu",weights_only=True))
    R.save(model,"work/before_head_fit.pt")
    start = evaluate(model,checks,True)
    head = model.model[10]
    weight0, bias0 = head.weight.clone(), head.bias.clone()
    gram = [R._new(head.in_channels,1) for _ in range(2)]
    luma = torch.tensor([.299,.587,.114],device=R.DEV).view(1,3,1,1)
    taps = []
    hook = head.register_forward_pre_hook(lambda module,args: taps.append(args[0]))
    for view in range(2):
        bank = make_bank(images[:40], 8600+view, vary_colors=bool(view))
        for scene,(hr,jpeg,clean) in enumerate(bank):
            side = 64
            coords = [(rng.randint(jpeg.shape[1]-side+1),rng.randint(jpeg.shape[2]-side+1))
                      for _ in range(8)]
            target = torch.stack([hr[:,4*y:4*(y+side),4*x:4*(x+side)] for y,x in coords]).float()/255
            for domain,low in enumerate((jpeg,clean)):
                inputs = torch.stack([low[:,y:y+side,x:x+side] for y,x in coords]).float()/255
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(inputs.contiguous(memory_format=torch.channels_last)).float()
                features = taps.pop()
                residual = ((target-out.clamp(0,1))*luma).sum(1)
                slope = (((out>0)&(out<1))*luma).sum(1)
                scene_weight = 1/(float(residual[:,24:-24,24:-24].square().mean()) + .00025)**.8
                for i in range(len(out)):
                    # One independently chosen HR phase in each LR cell, excluding context edges.
                    yy,xx = 24+rng.randint(4),24+rng.randint(4)
                    end_y,end_x=yy+4*(side-12),xx+4*(side-12)
                    region = features[i:i+1,:,yy-1:end_y-1,xx-1:end_x-1].float()
                    z = F.unfold(region,kernel_size=3,stride=4)[0].T.contiguous()
                    z = torch.cat((z,torch.ones_like(z[:,:1])),1)
                    z = z * slope[i,yy:end_y:4,xx:end_x:4].reshape(-1,1)
                    r = residual[i,yy:end_y:4,xx:end_x:4].reshape(-1,1)
                    g,b=gram[domain]
                    g.add_((z.T@z).double(),alpha=scene_weight)
                    b.add_((z.T@r).double(),alpha=scene_weight)
        del bank
    hook.remove()
    # Retain a bounded update only if validation improves. Normalize each domain
    # by its own accumulated scale before changing the source/clean tradeoff.
    best = start[:,0].mean()
    chosen = None
    for share in (.15,.40):
        g0,b0 = gram[0]
        g1,b1 = gram[1]
        scale = g0.diagonal().mean()/g1.diagonal().mean()
        g = (1-share)*g0 + share*scale*g1
        b = (1-share)*b0 + share*scale*b1
        for ridge in (.0001,.003):
            solution = R._solve(g,b,ridge).float().squeeze(1)
            for gain in (.5,1.):
                head.weight.copy_(weight0 + gain*solution[:-1].reshape(1,head.in_channels,3,3))
                head.bias.copy_(bias0 + gain*solution[-1])
                scores = evaluate(model,checks,True)
                source = scores[:,0].mean()
                clean_change = (scores-reference)[:,1].mean()
                print("head solve",share,ridge,gain,"source improvement",source-start[:,0].mean(),
                      "clean vs original",clean_change,flush=True)
                if source>best+.002 and clean_change>=-.70:
                    best,chosen = source,(share,ridge,gain)
                    R.save(model,OUTPUT)
    print("selected head update",chosen,flush=True)


def run():
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    state = json.load(open(PROGRESS)) if os.path.exists(PROGRESS) else {"stage": 0}
    stage = state["stage"]
    if stage == len(SCHEDULE):
        calibrate()
        select_full()
        with open(PROGRESS,"w") as f:
            json.dump({"stage":stage+1},f)
        return
    if stage > len(SCHEDULE):
        print("Scheduled training and output calibration are complete.")
        return
    steps, side, batch, rate, clean = SCHEDULE[stage]
    seed = 12017 + 31*stage
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    net = R.load().to(memory_format=torch.channels_last)
    images = R.fit_hr()
    distributed = stage >= 2
    validation = validation_set(images[40:46], distributed)
    teacher = R.load().to(memory_format=torch.channels_last) if stage and clean else None
    base = evaluate(net, validation, distributed)
    if stage:
        net.load_state_dict(torch.load(OUTPUT, map_location="cpu", weights_only=True))
    if stage == 6:
        R.save(net,"work/before_source_only.pt")
    start = evaluate(net, validation, distributed) if stage else base
    print("base JPEG/bicubic per scene", base.round(3).tolist(), flush=True)
    print("start mean", start.mean(0), flush=True)
    ema = R.load().to(memory_format=torch.channels_last)
    ema.load_state_dict(net.state_dict())
    params = list(net.parameters())
    averages = list(ema.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=rate, fused=True)
    auxiliary = None
    if stage == 3:
        # Decode a clean-LR residual from early trunk features only during training.
        # Saving the original model excludes this temporary readout by construction.
        auxiliary = torch.nn.Conv2d(64,3,3,padding=1,device=R.DEV)
        torch.nn.init.zeros_(auxiliary.weight)
        torch.nn.init.zeros_(auxiliary.bias)
        features = []
        handle = net.model[1].sub[5].register_forward_hook(
            lambda module, args, result: features.append(result))
        opt.add_param_group({"params":auxiliary.parameters(), "lr":rate*5})
    scaler = torch.amp.GradScaler("cuda", init_scale=512.)
    luma = torch.tensor([.299,.587,.114],device=R.DEV).view(1,3,1,1)
    variances = torch.full((80,),.002,device=R.DEV)
    running_drop = torch.tensor(.5,device=R.DEV)
    blend = R.load().to(memory_format=torch.channels_last) if stage in (5,6) else None
    if blend is not None:
        initial = [p.detach().clone() for p in params]
        blended = list(blend.parameters())
    best = start[:,0].mean()
    bank = None
    begin = time.time()
    for step in range(1, steps+1):
        if (step-1) % 360 == 0:
            del bank
            bank = make_bank(images[:40], seed+step, vary_colors=stage > 0)
        fraction = (step-1)/steps
        factor = .22 + .78*(1+math.cos(math.pi*fraction))*.5
        opt.param_groups[0]["lr"] = rate*factor*min(1.,step/20)
        if auxiliary is not None:
            opt.param_groups[1]["lr"] = 5*opt.param_groups[0]["lr"]
        x, y, scene_ids, clean_x = batch_from(bank,rng,batch,side,clean)
        if teacher is not None:
            nclean = round(batch * clean)
            if stage == 4:
                # The pristine LR determines much of the predictable HR detail.
                # Sample a symmetry of the frozen teacher to reduce label noise.
                flip = step % 2 == 0
                rotation = (step//2) % 4
                view = clean_x.flip((3,)) if flip else clean_x
                view = torch.rot90(view,rotation,(2,3)).contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda",dtype=torch.float16):
                    anchor = teacher(view).float().clamp(0,1)
                anchor = torch.rot90(anchor,-rotation,(2,3))
                if flip:
                    anchor = anchor.flip((3,))
                delta = anchor[nclean:]-y[nclean:]
                low = F.interpolate(F.avg_pool2d(delta,4),scale_factor=4,mode="bicubic",align_corners=False)
                y[nclean:] += .40*(delta - .8*low)
                anchor = anchor[:nclean]
            else:
                with torch.autocast("cuda", dtype=torch.float16):
                    anchor = teacher(x[:nclean]).float().clamp(0,1)
            if stage != 5:
                y[:nclean].lerp_(anchor,.65)
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            with torch.autocast("cuda", dtype=torch.float16):
                sr = net(x)
            if stage == 5:
                loss = constrained_loss(sr,y,anchor,nclean,luma,scene_ids,variances,running_drop)
            elif distributed:
                loss = scene_loss(sr,y,luma,scene_ids,variances)
            else:
                loss = criterion(sr,y,luma)
            if auxiliary is not None:
                with torch.autocast("cuda",dtype=torch.float16):
                    correction = auxiliary(features.pop()).float()
                low_err = (x + correction - clean_x)[:,:,4:-4,4:-4]
                low_rms = ((low_err*luma).sum(1).square().mean((1,2))+1e-6).sqrt()
                low_rgb = (low_err.square()+1e-6).sqrt().mean((1,2,3))
                loss = loss + .18*((.75*low_rms+.25*low_rgb)/(low_rms.detach()+.012).sqrt()).mean()
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params,1.)
        scaler.step(opt)
        scaler.update()
        torch._foreach_lerp_(averages, params, max(.012,1/min(step,100)))
        if step%100 == 0:
            print("step",stage,step,"loss",round(float(loss),5),"seconds",round(time.time()-begin),flush=True)
        if step in {100, steps//2, steps}:
            scores = evaluate(ema, validation, distributed)
            gains = scores-base
            print("validation",step,"gains",gains.round(3).tolist(),"mean",gains.mean(0),flush=True)
            metric = scores[:,0].mean()
            if gains[:,1].mean() >= -.70 and metric > best:
                R.save(ema, OUTPUT)
                best = metric
                print("saved",flush=True)
            elif stage==0 and step==100 and not os.path.exists(OUTPUT):
                R.save(R.load(),OUTPUT)
            if blend is not None:
                fractions = (.60,) if stage == 5 else (.20,.40,.60,.80)
                for amount in fractions:
                    for dst, previous, current in zip(blended,initial,averages):
                        torch.lerp(previous,current,amount,out=dst)
                    scores = evaluate(blend,validation,distributed)
                    gains = (scores-base).mean(0)
                    print("interpolation",amount,step,"mean gains",gains,flush=True)
                    if gains[1]>=-.70 and scores[:,0].mean()>best:
                        best=scores[:,0].mean()
                        R.save(blend,OUTPUT)
                        print("saved interpolated state",flush=True)
    if auxiliary is not None:
        handle.remove()
    with open(PROGRESS,"w") as f:
        json.dump({"stage":stage+1},f)


if __name__ == "__main__":
    run()
