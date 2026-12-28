"""Run from the GPU case directory with degrade.py beside this script."""
import time
import shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade


def images():
    return [np.ascontiguousarray(a[:a.shape[0]//8*8, :a.shape[1]//8*8]) for a in R.fit_hr()]


def setup():
    torch.set_grad_enabled(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def training_data(hrs, seed):
    rng = np.random.RandomState(seed + 912)
    def resident(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to("cuda").permute(2,0,1)
    def triplet(h):
        return resident(h), resident(degrade(h)), resident(R.bicubic(h))
    data = [triplet(h) for h in hrs]
    for h in hrs:
        # Change the HR sampling phase. In half of these variants also vary image scale.
        y, x = rng.randint(8, size=2)
        h = h[y:,x:]
        scale = rng.choice([1.,1.,.86,.69])
        sz = tuple(int(n*scale)//8*8 for n in h.shape[:2])
        h = h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        z = R.to_t(h)[None]
        if scale != 1.:
            z = F.interpolate(z,size=sz,mode="bicubic",align_corners=False,antialias=True)
        ex = rng.uniform(.93,1.07)*rng.uniform(.96,1.04,(3,1,1))
        z = z.clamp(0,1).pow(rng.uniform(.9,1.1)) * z.new_tensor(ex)
        data.append(triplet(R.to_img(z[0])))
    return data


def quality(net, hrs):
    rows = []
    for hr in hrs[40:]:
        row = []
        for lr in (degrade(hr), R.bicubic(hr)):
            err = []
            for fy, fx in ((.25,.25),(.7,.65)):
                size = 112
                y = int((lr.shape[0]-size)*fy)
                x = int((lr.shape[1]-size)*fx)
                inp = R.to_t(lr[y:y+size,x:x+size])[None]
                truth = R.to_t(hr[4*y:4*(y+size),4*x:4*(x+size)])
                sr = net(inp)[0]
                err.append(10**(-R.psnr_y(sr, truth, 24)/10))
            row.append(-10*np.log10(np.mean(err)))
        rows.append(row)
    return np.array(rows)


def image_errors(net, data, luma):
    """Estimate per-image error for mean image PSNR weighting."""
    estimates = []
    for hr, source, clean in data:
        domains = []
        size = 60
        for lr in (source, clean):
            xs, ys = [], []
            for fy,fx in ((.2,.2),(.2,.8),(.5,.5),(.8,.2),(.8,.8)):
                y = int((lr.shape[1]-size)*fy)
                x = int((lr.shape[2]-size)*fx)
                xs.append(lr[:,y:y+size,x:x+size])
                ys.append(hr[:,4*y:4*(y+size),4*x:4*(x+size)])
            inp = torch.stack(xs).float().div_(255).contiguous(memory_format=torch.channels_last)
            gt = torch.stack(ys).float().div_(255)
            with torch.autocast("cuda",dtype=torch.float16):
                sr = net(inp).float()
            delta = ((sr-gt)*luma).sum(1)[:,16:-16,16:-16]
            domains.append((delta.square().mean()+.0001).sqrt())
        estimates.append(torch.stack(domains))
    return torch.stack(estimates)


def stage(index, steps, rate, clean_count, seed, patch=36, batch=12, real_count=0):
    setup()
    hrs = images()
    net = R.load().to(memory_format=torch.channels_last)
    teacher = R.load().to(memory_format=torch.channels_last)
    if index:
        net.load_state_dict(torch.load("submission/edited.pt",map_location="cpu",weights_only=True))
    else:
        print("original",quality(teacher, hrs).round(3).tolist(),flush=True)
    import copy
    avg = copy.deepcopy(net)
    weights = list(net.parameters())
    shadow = list(avg.parameters())
    for p in weights:
        p.requires_grad_(True)
    opt = torch.optim.Adam(weights, lr=rate, fused=True)
    data = training_data(hrs[:40], seed)
    targets = [torch.from_numpy(a).permute(2,0,1).to("cuda")
               for k,a in enumerate(R.targets()) if k % 4] if real_count else []
    coordinate = torch.arange(patch,device="cuda") % 2
    tap = torch.arange(-7.5,8,device="cuda")
    tap = torch.softmax(-.5*(tap/2.).square(),dim=0)
    optical_kernel = (tap[:,None]*tap[None,:]).expand(3,1,16,16).contiguous()
    rng = np.random.RandomState(seed)
    rgb_y = torch.tensor([.299,.587,.114],device="cuda")[None,:,None,None]
    difficulty = image_errors(net,data,rgb_y) if index>=4 else None
    t0 = time.monotonic()
    losses = []
    for i in range(steps):
        xs, ys, red_pos, example_ids = [], [], [], []
        for j in range(batch):
            real = j >= batch-real_count
            if real:
                lr = targets[rng.randint(len(targets))]
            else:
                pool = 40 if rng.randint(3)==0 else len(data)
                image_id = rng.randint(pool)
                hr, lr, clean = data[image_id]
                example_ids.append(image_id)
                if j < clean_count:
                    lr = clean
            y = rng.randint(lr.shape[1]-patch+1)
            x = rng.randint(lr.shape[2]-patch+1)
            xs.append(lr[:,y:y+patch,x:x+patch])
            if not real:
                ys.append(hr[:,4*y:4*(y+patch),4*x:4*(x+patch)])
            red_pos.append([y%2,x%2])
        X = torch.stack(xs).float().div_(255)
        Y = torch.stack(ys).float().div_(255)
        parity = np.array(red_pos)
        if rng.randint(2):
            X,Y = X.flip([2]),Y.flip([2])
            parity[:,0] ^= 1
        if rng.randint(2):
            X,Y = X.flip([3]),Y.flip([3])
            parity[:,1] ^= 1
        if rng.randint(2):
            X,Y = X.transpose(2,3),Y.transpose(2,3)
            parity = parity[:,::-1]
        X = X.contiguous(memory_format=torch.channels_last)
        # Crop artificial patch edges before supervising the center.
        margin = 24 if index>=5 else 12
        crop = lambda a:a[:,:,margin:-margin,margin:-margin]
        Y = crop(Y)
        with torch.autocast("cuda", dtype=torch.float16):
            ref = crop(teacher(X[:clean_count])).float()
        with torch.enable_grad(), torch.autocast("cuda", dtype=torch.float16):
            full_sr = net(X).float()
            pred = crop(full_sr)
            diff = pred[:len(Y)]-Y
            luma = (diff*rgb_y).sum(1)
            per_patch_rms = (luma.square().mean((1,2))+0.000025).sqrt()
            loss = .47*diff.abs().mean()+.53*per_patch_rms.mean()
            if difficulty is not None:
                ids = torch.tensor(example_ids,device="cuda")
                domain = (torch.arange(len(ids),device="cuda")<clean_count).long()
                rms = difficulty[ids,domain]
                importance = (.045/rms).pow(.55)/(2*rms)
                weighted_mse = (luma.square().mean((1,2))*importance).mean()
                loss = .28*diff.abs().mean()+.17*per_patch_rms.mean()+.55*weighted_mse
            loss = loss + .32*(pred[:clean_count]-ref).abs().mean()
            if real_count:
                # Constrain the directly measured color at each sensor site.
                # The other two demosaiced channels contain redundant measurements.
                red = torch.as_tensor(parity[clean_count:].copy(),device="cuda")
                same_y = coordinate[None,:,None] == red[:,0,None,None]
                same_x = coordinate[None,None,:] == red[:,1,None,None]
                channel = (~same_y).long() + (~same_x).long()
                with torch.autocast("cuda",enabled=False):
                    projected = F.conv2d(full_sr[clean_count:].clamp(0,1),optical_kernel,
                                         stride=4,padding=6,groups=3)
                    observed_error = (projected-X[clean_count:]).gather(1,channel[:,None])
                    border = margin//4
                    residual = observed_error[:,:,border:-border,border:-border]
                    data_term = (residual.square().mean((1,2,3))+1e-6).sqrt().mean()
                    loss = loss + .22*data_term
            scaled_loss = loss * 64.
        decay = .12+.88*(1+np.cos(np.pi*i/steps))/2
        opt.param_groups[0]["lr"] = rate*decay*min(1.,(i+1)/24)
        opt.zero_grad(set_to_none=True)
        scaled_loss.backward()
        torch._foreach_mul_([p.grad for p in weights], 1./64.)
        torch.nn.utils.clip_grad_norm_(weights,1.)
        opt.step()
        torch._foreach_lerp_(shadow,[p.detach() for p in weights],max(.006,1/(i+1)))
        losses.append(loss.detach())
        if (i+1)%200 == 0 or i+1 == steps:
            print(index,i+1,round(float(torch.stack(losses).mean()),5),round(time.monotonic()-t0,1),flush=True)
            losses.clear()
        if (i+1)%400==0 or i+1==steps:
            R.save(avg, "submission/edited.pt")
    print("stage",index,"validation",quality(avg,hrs).round(3).tolist(),flush=True)


def main():
    # One bounded segment per relay invocation. For a fresh run the counter is absent.
    schedule = [
        (3000, 1.8e-4, 4, 121, 32, 12),
        (3000, 1.3e-4, 3, 122, 36, 12),
        (3000, 1.0e-4, 3, 123, 36, 14, 2),
        (2400, 8.0e-5, 3, 124, 44, 12, 2),
        (2800, 6.0e-5, 3, 125, 48, 12, 2),
        (2200, 4.5e-5, 2, 126, 56, 12, 2),
    ]
    counter = Path("work/adapt_stage.txt")
    i = int(counter.read_text()) if counter.exists() else 0
    if i < len(schedule):
        if i >= 2:
            shutil.copyfile("submission/edited.pt", "work/prior_stage.pt")
        stage(i, *schedule[i])
        counter.write_text(str(i+1))
    if int(counter.read_text()) == len(schedule):
        Path("work/prior_stage.pt").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
