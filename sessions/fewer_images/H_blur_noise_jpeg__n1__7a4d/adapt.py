"""Fit the 4x source model one stage per invocation in the GPU case folder.

The progress file records completed stages. Use a fresh work directory to
reproduce the run from the original weights. Crop coordinates are in LR pixels.
"""
import os
import shutil
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

OUT = "submission/edited.pt"
# Steps, peak learning rate, weight on clean input, teacher share of clean loss.
STAGES = [(2700, 0.00010, 0.25, 0.50),
          (3200, 0.000073, 0.24, 0.45),
          (3000, 0.000065, 0.18, 0.50),
          (4400, 0.000055, 0.19, 0.48),
          (2200, 0.000039, 0.115, 0.48)]
TRAIN = 40
P = 48
B = 8


def setup():
    torch.manual_seed(1963)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    os.makedirs("submission", exist_ok=True)


def pack(a):
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).to("cuda")


def examples():
    result = []
    for h in R.fit_hr():
        h = np.ascontiguousarray(h[:h.shape[0]//8*8, :h.shape[1]//8*8])
        result.append((pack(h), pack(degrade(h)), pack(R.bicubic(h))))
    return result


def augment_training(data, epoch, multiscale=False):
    rng = np.random.RandomState(21731 + epoch)
    extra = []
    for orig, _, _ in data[:TRAIN]:
        hr = orig.permute(1, 2, 0).contiguous().cpu().numpy()
        if rng.rand() < .5:
            hr = hr.transpose(1, 0, 2)
        if rng.rand() < .5:
            hr = hr[::-1]
        if rng.rand() < .5:
            hr = hr[:, ::-1]
        y, x = rng.randint(0, 16, 2)
        hr = hr[y:, x:]
        if multiscale and rng.rand() < .32:
            size = rng.uniform(.68,.97)
            hr = cv2.resize(hr, None, fx=size, fy=size, interpolation=cv2.INTER_AREA)
        hr = np.ascontiguousarray(hr[:hr.shape[0]//8*8, :hr.shape[1]//8*8])
        if rng.rand() < .45:
            # Augment the clean scene before forming both LR observations.
            gain = np.exp(rng.uniform(-.30, .30) + rng.uniform(-.08,.08,3))
            lut = np.rint(np.arange(256)[:,None]*gain+rng.uniform(-9,9)).clip(0,255)
            hr = cv2.LUT(hr, lut.astype(np.uint8)[:,None,:])
        extra.append((pack(hr), pack(degrade(hr)), pack(R.bicubic(hr))))
    return data[:TRAIN] + extra


def patches(data, rng, count, source):
    xs, ys = [], []
    for _ in range(count):
        hr, a, b = data[rng.randint(len(data))]
        lr = a if source else b
        r = rng.randint(lr.shape[1]-P+1)
        c = rng.randint(lr.shape[2]-P+1)
        x, y = lr[:,r:r+P,c:c+P], hr[:,4*r:4*(r+P),4*c:4*(c+P)]
        dims = tuple(d for d in (1, 2) if rng.rand()<0.5)
        if dims:
            x, y = x.flip(dims), y.flip(dims)
        xs.append(x)
        ys.append(y)
    return tuple(torch.stack(v).float().div_(255).contiguous(memory_format=torch.channels_last) for v in (xs,ys))


def check(net, data):
    """Fast checkpoint comparison on fixed paired crops of the ten reserved scenes."""
    rng = np.random.RandomState(862)
    scores = []
    for hr, a, b in data[TRAIN:]:
        item = []
        for _ in range(4):
            r = rng.randint(a.shape[1]-96+1)
            c = rng.randint(a.shape[2]-96+1)
            x = torch.stack([v[:,r:r+96,c:c+96] for v in (a,b)]).float()/255
            y = hr[:,4*r:4*(r+96),4*c:4*(c+96)].float()/255
            with torch.autocast("cuda", dtype=torch.float16):
                pred = net(x)
            item.append([R.psnr_y(p.float(), y, border=16) for p in pred])
        scores.append(np.mean(item,axis=0))
    print("PSNR model/bicubic by image",np.round(scores,3).tolist(),flush=True)
    print("mean",np.mean(scores,axis=0),flush=True)
    return np.array(scores)


def loss_rgb(sr, hr):
    """Mixed color fidelity and luminance loss, evaluated inside the crop."""
    e = (sr.float()-hr)[:,:,16:-16,16:-16]
    luma = e[:,0]*.299 + e[:,1]*.587 + e[:,2]*.114
    mae = .55*torch.sqrt(luma.square()+1e-6).mean()+.45*torch.sqrt(e.square()+1e-6).mean()
    rms = torch.sqrt(luma.square().mean((1, 2))+2.5e-5).mean()
    return .65*mae + .35*rms


def source_loss(sr, hr, stage):
    if stage < 2:
        return loss_rgb(sr, hr)
    e = (sr.float()-hr)[:,:,24:-24,24:-24]
    y = .299*e[:,0:1] + .587*e[:,1:2] + .114*e[:,2:3]
    low = F.avg_pool2d(y, 4, 4)
    def patch_rms(v):
        return (v.square().mean((1,2,3))+4e-6).sqrt()
    luma_rms = patch_rms(y)
    if stage >= 4:
        # An equal relative reduction in MSE has equal value in PSNR.
        # Bound that weighting to retain supervision on difficult textures.
        weight = (.04/(luma_rms.detach()+.012)).clamp(.65,1.65)
    else:
        weight = 1.0
    return (.24*torch.sqrt(e.square()+1e-6).mean() +
            .55*(weight*luma_rms).mean() + .21*(weight*patch_rms(low)).mean())


def fill_constant_patch(lr, hr, rng):
    # A constant HR patch also has this exact color under bicubic reduction.
    color = hr[0, :, 2*P, 2*P].clone()
    if rng.rand() < .70:
        gray = color.mean()
        if rng.rand() < .5:
            gray = gray.square()
        jitter = torch.as_tensor(rng.randint(-3,4,3), device=hr.device)
        color = ((255*gray).round()+jitter).clamp(0,255)/255
    lr[0] = color[:,None,None]
    hr[0] = color[:,None,None]


def train_stage(net, teacher, data, n):
    steps, peak, share, distill = STAGES[n]
    opt = torch.optim.Adam(net.parameters(), lr=peak, fused=True)
    rng = np.random.RandomState(415+n)
    scaler = torch.amp.GradScaler("cuda",init_scale=512.)
    t0 = time.time()
    train_data = data[:TRAIN]
    average = None
    params = list(net.parameters())
    for step in range(steps):
        if n and step % 800 == 0:
            train_data = augment_training(data, n*10 + step//800, multiscale=n>=2)
        clean = max(1,min(B-1,int(B*share+rng.rand())))
        a, ha = patches(train_data,rng,B-clean,True)
        b, hb = patches(train_data,rng,clean,False)
        flat = n >= 3 and rng.rand() < .22
        if flat:
            fill_constant_patch(b,hb,rng)
        with torch.autocast("cuda",dtype=torch.float16):
            tb = teacher(b).float().clamp_(0,1)
        ratio = .12+.88*.5*(1+np.cos(np.pi*step/steps))
        for g in opt.param_groups:
            g['lr'] = peak*min(1,(step+1)/24)*ratio
        with torch.enable_grad(), torch.autocast("cuda",dtype=torch.float16):
            sr = net(torch.cat((a,b)))
            clean_sr = sr[B-clean:]
            loss = (1-share)*source_loss(sr[:B-clean],ha,n)+share*((1-distill)*loss_rgb(clean_sr,hb)+distill*loss_rgb(clean_sr,tb))
            if flat:
                error = (clean_sr[:1].float()-hb[:1])[:,:,32:-32,32:-32]
                loss = loss + .065*torch.sqrt(error.square()+1e-7).mean()
            scaled_loss = scaler.scale(loss)
        opt.zero_grad(set_to_none=True)
        scaled_loss.backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),.5)
        scaler.step(opt)
        scaler.update()
        if n and step >= steps-400 and step % 8 == 0:
            if average is None:
                average = [p.detach().clone() for p in params]
            else:
                torch._foreach_lerp_(average, params, .045)
        if (step+1)%200==0 or step+1==steps:
            torch.cuda.synchronize()
            print(n,step+1,"loss",float(loss),"seconds",round(time.time()-t0,1),flush=True)
            R.save(net, OUT)
    if average is not None:
        torch._foreach_copy_(params, average)
        R.save(net, OUT)


def run(start=0, stop=None, input_path=OUT):
    global P, B
    setup()
    data = examples()
    teacher=R.load().to(memory_format=torch.channels_last)
    net=R.load().to(memory_format=torch.channels_last)
    if start:
        net.load_state_dict(torch.load(input_path, map_location='cpu',weights_only=True))
    else:
        check(teacher,data)
    net.requires_grad_(True)
    for n in range(start,len(STAGES) if stop is None else stop):
        P = 48 if n < 2 else (64 if n < 4 else 80)
        B = 8 if n < 4 else 6
        if n >= 2:
            R.save(net, "work/previous_stage.pt")
        train_stage(net,teacher,data,n)
        check(net,data)


def finalize(input_path):
    previous = torch.load("work/previous_stage.pt", map_location="cpu", weights_only=True)
    latest = torch.load(input_path, map_location="cpu", weights_only=True)
    averaged = {k: torch.lerp(previous[k], latest[k], .5) for k in previous}
    net = R.load()
    net.load_state_dict(averaged, strict=True)
    R.save(net, OUT)
    print("Saved the average of the final two stages to", OUT, flush=True)


if __name__ == "__main__":
    progress = "work/completed_stages.txt"
    if os.path.isfile(progress):
        with open(progress) as f:
            current = int(f.read().strip())
    else:
        current = 0
    if current <= len(STAGES):
        # The submission is updated during training. Keep an immutable stage
        # input so an interrupted invocation can restart the same stage.
        stage_input = f"work/input_stage_{current}.pt"
        if current and not os.path.isfile(stage_input):
            shutil.copyfile(OUT, stage_input+".tmp")
            os.replace(stage_input+".tmp", stage_input)
        if current == len(STAGES):
            finalize(stage_input)
        else:
            run(current, current+1, stage_input)
        with open(progress+".tmp", "w") as f:
            f.write(str(current+1))
        os.replace(progress+".tmp", progress)
        if current:
            os.remove(stage_input)


