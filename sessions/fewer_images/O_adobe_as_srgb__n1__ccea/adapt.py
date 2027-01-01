import copy
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import resolve as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
from degrade import degrade

OUT = "submission/edited.pt"
# Each stage can run in its own relay job. Stages after zero start from the
# preceding EMA state, with fresh Adam moments and a fresh reproducible RNG.
STAGES = [
    # steps, LR crop, batch, starting/ending lr, fraction of ordinary pairs
    (1200, 40, 8, 0.00012, 0.000035, 0.30),
    (2600, 48, 10, 0.000075, 0.000018, 0.30),
    (3400, 56, 12, 0.000065, 0.000014, 0.25),
]


def tensor_u8(a):
    return torch.from_numpy(np.ascontiguousarray(a)).cuda().permute(2, 0, 1)


def variant(hr, sigma, power=1., cubic=False):
    # Alternate optical footprints for the uncertainty check and training.
    u = torch.arange(-13.5, 14., device="cuda")
    if cubic:
        t = torch.arange(-7.5, 8., device="cuda")
        z = t.abs()/4
        taps = torch.where(z <= 1, 1.5*z**3-2.5*z**2+1,
                           -.5*z**3+2.5*z**2-4*z+2)
        k = ((-.5*((u[:,None]-t[None])/sigma).square()).exp()*taps).sum(1)
    else:
        k = (-.5*(u/sigma).square()).exp()
    k /= k.sum()
    x = hr[None].float().div(255).pow(power)
    for axis in (3,2):
        horizontal = axis == 3
        pad = (12,12,0,0) if horizontal else (0,0,12,12)
        filt = k.view(1,1,1,-1) if horizontal else k.view(1,1,-1,1)
        stride = (1,4) if horizontal else (4,1)
        x = F.conv2d(F.pad(x,pad,mode="reflect"),filt.expand(3,1,-1,-1),
                     stride=stride,groups=3)
    return x[0].clamp(0,1).pow(1/power).mul(255).round().byte()


def datasets(stage):
    train, held = [], []
    arng = np.random.RandomState(316)
    def training_views(pair):
        if stage < 2:
            return pair
        h = pair[0]
        return pair + (
            variant(h,arng.uniform(2.03,2.36),arng.uniform(.95,1.18)),
            variant(h,arng.uniform(2.44,2.79),arng.uniform(.95,1.18)),
            variant(h,arng.uniform(2.24,2.56),arng.uniform(1.15,1.80)),
            variant(h,arng.uniform(1.8,2.24),cubic=True),
        )
    for i, a in enumerate(R.fit_hr()):
        h, w = a.shape[:2]
        hr = a[:h // 8 * 8, :w // 8 * 8]
        pair = tuple(tensor_u8(z) for z in (hr, degrade(hr), R.bicubic(hr)))
        if i % 5 == 4:
            if stage >= 2:
                h = pair[0]
                pair += (variant(h,2.1), variant(h,2.7), variant(h,2.4,1.5),
                         variant(h,2.,cubic=True))
            held.append(pair)
        else:
            pair = training_views(pair)
            train.append(pair)
            if stage:
                scale = (.58, .69, .8, .9)[i % 4]
                shape = tuple(max(8, int(d*scale)//8*8) for d in hr.shape[:2])
                small = F.interpolate(pair[0][None].float(), size=shape,
                                      mode="bicubic", antialias=True, align_corners=False)
                small = small[0].round().clamp(0,255).byte().permute(1,2,0).cpu().numpy()
                if i % 3 != 0:
                    train.append(pair)
                small_pair = tuple(tensor_u8(z) for z in (small, degrade(small), R.bicubic(small)))
                train.append(training_views(small_pair))
    return train, held


def predict(net, batch):
    return net(batch.contiguous(memory_format=torch.channels_last)).float()


def validation(net, held):
    db = []
    for hr, model, clean, *variants in held:
        per_view = []
        for fy, fx in ((.22,.25),(.72,.77),(.53,.46)):
            h, w = model.shape[-2:]
            n = 112
            i, j = int((h-n)*fy), int((w-n)*fx)
            ref = hr[:,4*i:4*(i+n),4*j:4*(j+n)].float()/255
            xx = torch.stack([v[:, i:i+n, j:j+n] for v in (model, clean, *variants)]).float()/255
            with torch.autocast("cuda",dtype=torch.float16):
                sr = predict(net, xx)
            per_view.append([R.psnr_y(z,ref,border=24) for z in sr])
        db.append(np.mean(per_view,axis=0))
    return np.array(db)


def save(net, path):
    part = path + ".part"
    R.save(net, part)
    os.replace(part,path)


def train_stage(stage):
    torch.manual_seed(778+stage)
    rng = np.random.RandomState(1071+stage)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    train, held = datasets(stage)
    net = R.load().to(memory_format=torch.channels_last)
    base = validation(net, held)
    if stage:
        net.load_state_dict(torch.load(OUT,map_location="cpu",weights_only=True))
    else:
        Path(OUT).parent.mkdir(parents=True, exist_ok=True)
        save(net, OUT)
    ema = copy.deepcopy(net)
    steps, size, batch, lr0, lr1, p_clean = STAGES[stage]
    net.requires_grad_(True)
    params = list(net.parameters())
    avg = list(ema.parameters())
    opt = torch.optim.Adam(params,lr=lr0,fused=True)
    scaler = torch.amp.GradScaler("cuda",init_scale=512.)
    weights = torch.tensor([.299,.587,.114],device="cuda")[None,:,None,None]
    start = time.monotonic()
    criterion = np.array([1.,0.]) if stage < 2 else np.array([.56,0.,.16,.14,.07,.07])
    best_score = -1e3
    if stage:
        old = (validation(ema,held)-base).mean(0)
        if old[1] >= -.82:
            best_score = old @ criterion
    for step in range(1,steps+1):
        t = (step-1)/max(1,steps-1)
        opt.param_groups[0]["lr"] = lr1+(lr0-lr1)*.5*(1+math.cos(math.pi*t))
        xx, yy = [], []
        for _ in range(batch):
            hr, model, clean, *variants = train[rng.randint(len(train))]
            v = clean if rng.random_sample() < p_clean else model
            if variants and v is model and rng.rand() < .51:
                v = variants[rng.randint(len(variants))]
            i, j = (rng.randint(d-size+1) for d in v.shape[-2:])
            x, y = v[:,i:i+size,j:j+size], hr[:,4*i:4*(i+size),4*j:4*(j+size)]
            flip = rng.randint(8)
            if flip & 1:
                x, y = x.flip([1]), y.flip([1])
            if flip & 2:
                x, y = x.flip([2]), y.flip([2])
            if flip & 4:
                x, y = x.transpose(1,2), y.transpose(1,2)
            xx.append(x)
            yy.append(y)
        inp = torch.stack(xx).float()/255
        ref = torch.stack(yy).float()/255
        with torch.enable_grad():
            with torch.autocast("cuda",dtype=torch.float16):
                sr = predict(net, inp)
            err = (sr-ref)[:,:,12:-12,12:-12]
            ey = (err*weights).sum(1)
            # Per-crop RMS gives each crop similar influence on the log-error
            # metric. RGB L1 supplies gradients for the colour components.
            loss = .72*(ey.square().mean((1,2))+1.e-5).sqrt().mean() + .28*err.abs().mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params,1.)
            scaler.step(opt)
            scaler.update()
        torch._foreach_lerp_(avg,params,max(.012,1./step))
        if step % 100 == 0:
            print("stage",stage,"step",step,"loss",round(loss.item(),5),"seconds",round(time.monotonic()-start,1),flush=True)
        if step in {100,steps//2,steps}:
            db = validation(ema,held)
            delta = db-base
            score, clean = delta.mean(0) @ criterion, delta.mean(0)[1]
            print("mean PSNR model/bicubic",db.mean(0).round(3),"gains",delta.mean(0).round(3),"per-image gains",delta.T[:2].round(3).tolist(),flush=True)
            if clean>=-.82 and score>best_score:
                save(ema,OUT)
                best_score=score
                print("saved step",step,flush=True)


def verify_submission(montage=False):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    original, edited = R.load(), R.load()
    state = torch.load(OUT, map_location="cpu", weights_only=True)
    initial = original.state_dict()
    assert set(state) == set(initial)
    assert all(t.shape == state[k].shape and t.dtype == state[k].dtype for k,t in initial.items())
    edited.load_state_dict(state, strict=True)
    assert all(torch.isfinite(p).all() for p in edited.parameters())
    print("keys",len(state),"parameters",sum(p.numel() for p in edited.parameters()),
          "file bytes",Path(OUT).stat().st_size)
    for h, w in ((8,8),(16,8),(24,40)):
        test = np.full((h,w,3), [7,128,252], dtype=np.uint8)
        result = degrade(test)
        assert result.dtype == np.uint8 and np.array_equal(result,test[::4,::4])
        assert np.array_equal(result,degrade(test))
    print("constant, dimensions, repeatability OK")
    target = R.targets()[0]
    inp = R.to_t(target)
    luma = torch.tensor([.299,.587,.114], device="cuda")[:,None,None]
    panels = []
    for name, net in (("original",original),("edited",edited)):
        sr = net(inp[None])[0]
        out = R.to_img(sr)
        error = ((R.to_t(degrade(out))-inp)*luma).sum(0)[4:-4,4:-4]*255
        print(name,"target round-trip luminance RMS, mean, absolute 99th percentile",
              error.square().mean().sqrt().item(), error.mean().item(), error.abs().quantile(.99).item())
        print(name,"target out-of-range fraction",((sr<0)|(sr>1)).float().mean().item())
        lum = (sr*luma).sum(0)
        grad = (lum[1:,1:]-lum[:-1,1:]).square()+(lum[1:,1:]-lum[1:,:-1]).square()
        print(name,"target gradient RMS",grad.mean().sqrt().item()*255)
        pseudo = target[:target.shape[0]//8*8,:target.shape[1]//8*8]
        internal = net(R.to_t(degrade(pseudo))[None])[0]
        print(name,"target internal-scale PSNR",R.psnr_y(internal,R.to_t(pseudo)))
        if montage:
            panels.append(np.concatenate([out[4*i:4*i+224,4*j:4*j+224]
                                         for i,j in ((74,45),(154,225),(194,390))],axis=1))
    if montage:
        import cv2
        cv2.imwrite("target_detail.png",np.concatenate(panels,axis=0)[...,::-1])
    rows = []
    for i, image in enumerate(R.fit_hr()):
        if i % 5 != 4:
            continue
        h, w = image.shape[:2]
        hr = image[:h//8*8,:w//8*8]
        ref = R.to_t(hr)
        db = []
        for lr in (degrade(hr), R.bicubic(hr)):
            inp = R.to_t(lr)[None]
            db.append([R.psnr_y(net(inp)[0],ref) for net in (original,edited)])
        rows.append(db)
        print("image",i,"modeled and bicubic PSNR (original, edited)",np.round(db,4).tolist(),flush=True)
    values = np.array(rows)
    means = values.mean(0)
    print("full-image means",means,"gains",means[:,1]-means[:,0])
    print("last six gains",(values[4:,:,1]-values[4:,:,0]).mean(0))
    R.save(edited,"submission/edited.pt")
    saved = torch.load(OUT, map_location="cpu", weights_only=True)
    assert saved.keys() == state.keys() and all(torch.equal(v,state[k]) for k,v in saved.items())
    print("state dict readback OK")


def run():
    # One relay invocation per stage keeps each job below the execution limit.
    marker = Path("work/adapt.next")
    stage = int(marker.read_text()) if marker.exists() else 0
    if stage < len(STAGES):
        train_stage(stage)
        stage += 1
        temporary = marker.with_suffix(".next.tmp")
        temporary.write_text(str(stage))
        temporary.replace(marker)
    if stage == len(STAGES):
        verify_submission()
        marker.unlink()
    else:
        print("Saved stage",stage,"of",len(STAGES),"; run adapt.py again to continue.",flush=True)


if __name__ == "__main__":
    run()


