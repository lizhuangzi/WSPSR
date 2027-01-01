"""Run in the provided case directory. Each invocation completes one stage."""
import copy
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade, _source_mean, _project


FIT = 38
PATH = "submission/edited.pt"
MARK = "work/completed_stage.txt"
# steps, learning rate, batch size, LR patch size
SCHEDULE = [(500, 1.8e-4, 12, 32), (1100, 8e-5, 12, 40), (2200, 6e-5, 12, 40), (2600, 5e-5, 12, 48), (2000, 3.5e-5, 12, 48), None, (1900, 3e-5, 12, 48)]
DEVICE = "cuda"


def tensor8(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to(DEVICE).permute(2, 0, 1)


def batches(data, rng, batch_size, size, fresh):
    xs, cs, hs = [], [], []
    clean_count = batch_size // 4
    for j in range(batch_size):
        noisy, clean, hr = data[rng.randint(len(data))]
        h, w = clean.shape[-2:]
        i, k = rng.randint(h - size + 1), rng.randint(w - size + 1)
        lr = clean if j < clean_count else noisy
        patch = lr[:, i:i+size, k:k+size]
        if fresh and j >= clean_count:
            patch = (patch.float() + torch.randn_like(patch, dtype=torch.float32)*6.9).round().clamp(0,255)
        xs.append(patch)
        cs.append(clean[:, i:i+size, k:k+size])
        hs.append(hr[:, 4*i:4*(i+size), 4*k:4*(k+size)])
    transpose, flip_y, flip_x = rng.randint(2, size=3)
    def pack(items):
        x = torch.stack(items).float().div_(255)
        if transpose:
            x = x.transpose(2, 3)
        if flip_y:
            x = x.flip([2])
        if flip_x:
            x = x.flip([3])
        return x.contiguous(memory_format=torch.channels_last)
    return pack(xs), pack(cs), pack(hs), clean_count


def source_risk(net, x, direction, training, luminance=False):
    # Monte Carlo SURE in units of the noise variance. Differentiate both evaluations.
    eps = 2. if training else 1.
    with torch.autocast('cuda', dtype=torch.float16, enabled=training):
        sr = net(torch.cat([x, x + (eps/255)*direction]))
    center, moved = _project(sr.float().clamp(0,1)).chunk(2)
    residual = ((center-x)*(255/6.9)).square()
    divergence = (moved-center)*(255/eps)*direction
    local = (F.avg_pool2d(x,5,1,2)*25-x)/24
    mask = ((local>.11)&(local<.89))[:,:,8:-8,8:-8]
    risk = (residual + 2*divergence - 1)[:,:,8:-8,8:-8]
    rgb_risk = (risk*mask).sum()/mask.sum().clamp_min(1)
    if not luminance:
        return rgb_risk
    w = torch.tensor([.299,.587,.114],device=x.device)[None,:,None,None]
    squared_norm = w.square().sum()
    ydiff = ((center-x)*w).sum(1)
    ymove = ((moved-center)*w).sum(1)
    yprobe = (direction*w).sum(1)
    yrisk = (ydiff*(255/6.9)).square()/squared_norm + 2*(255/eps)*ymove*yprobe/squared_norm - 1
    valid = mask.all(1)
    yrisk = (yrisk[:,8:-8,8:-8]*valid).sum()/valid.sum().clamp_min(1)
    return .45*rgb_risk + .55*yrisk


def target_patches(images,rng,size):
    patches = []
    for _ in range(4):
        a = images[rng.randint(len(images))]
        h,w = a.shape[-2:]
        i,j = rng.randint(h-size+1),rng.randint(w-size+1)
        patches.append(a[:,i:i+size,j:j+size])
    return torch.stack(patches).contiguous(memory_format=torch.channels_last)


def test_risk(net, images, luminance=False):
    out = []
    g = torch.Generator(device=DEVICE).manual_seed(874)
    for a in images:
        h,w = a.shape[-2:]
        scores = []
        for fy,fx in [(.21,.22),(.73,.42),(.55,.80),(.33,.64)]:
            i,j = int((h-144)*fy),int((w-144)*fx)
            x = a[None,:,i:i+144,j:j+144]
            v = torch.randint(0,2,x.shape,generator=g,device=DEVICE).float()*2-1
            scores.append(float(source_risk(net,x,v,False,luminance))*6.9**2)
        out.append(np.mean(scores))
    return np.array(out)


def prefix(net, x):
    x = net.model[0](x)
    for block in net.model[1].sub[:4]:
        x = block(x)
    return x


def eval_crops(orig, net, hrs):
    metrics = {}
    for name, maker in [('source model', degrade), ('bicubic', R.bicubic)]:
        results = []
        for index, hr in enumerate(hrs):
            x, y = R.to_t(maker(hr)), R.to_t(hr)
            h, w = x.shape[-2:]
            errors = [[], []]
            for fy, fx in [(.22,.28),(.68,.73),(.5,.45)]:
                i, j = int((h-112)*fy), int((w-112)*fx)
                patch = x[None,:,i:i+112,j:j+112]
                ref = y[:,4*i:4*(i+112),4*j:4*(j+112)]
                for row, model in zip(errors, [orig,net]):
                    sr = model(patch)[0]
                    row.append(10**(-R.psnr_y(sr,ref,24)/10))
            results.append(-10*np.log10(np.mean(errors,axis=1)))
        results = np.array(results)
        metrics[name] = results[:,1] - results[:,0]
        print(name,'orig/edit means',np.round(results.mean(0),3),
              'individual deltas',np.round(results[:,1]-results[:,0],3),flush=True)


    return metrics


def save(net):
    R.save(net, PATH+'.new')
    os.replace(PATH+'.new', PATH)


def calibrate_readout(orig, net, hrs):
    """Ridge-fit a small common RGB update using per-scene luminance errors."""
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.RandomState(1901)
    torch.manual_seed(1901)
    prior = copy.deepcopy(net)
    final = net.model[10]
    width = final.in_channels * 9 + 1
    total_g = torch.zeros(width, width, dtype=torch.float64, device=DEVICE)
    total_b = torch.zeros(width, 1, dtype=torch.float64, device=DEVICE)
    weights = torch.tensor([.299, .587, .114], device=DEVICE)[None, :, None, None]
    features = []
    handle = final.register_forward_pre_hook(lambda module, inputs: features.append(inputs[0]))
    side = 52
    for a in hrs[:FIT]:
        hr, clean, mean = tensor8(a), tensor8(R.bicubic(a)), _source_mean(a)[0]
        scene_g, scene_b = torch.zeros_like(total_g), torch.zeros_like(total_b)
        energy = torch.zeros((), device=DEVICE)
        count = 0
        for rep in range(8):
            xs, ys = [], []
            for j in range(6):
                i = rng.randint(clean.shape[1]-side+1)
                k = rng.randint(clean.shape[2]-side+1)
                region = (slice(None),slice(i,i+side),slice(k,k+side))
                if j < 2:
                    patch = clean[region].float()
                else:
                    m = mean[region]
                    patch = (m+6.9*torch.randn_like(m)).round().clamp(0,255)
                xs.append(patch)
                ys.append(hr[:,4*i:4*(i+side),4*k:4*(k+side)])
            pred = net(torch.stack(xs).float()/255)
            feat = features.pop()
            y = torch.stack(ys).float()/255
            top, left = 16+rng.randint(4), 16+rng.randint(4)
            region = (slice(None),slice(None),slice(top,-16,4),slice(left,-16,4))
            target = ((y[region]-pred[region].clamp(0,1))*weights).sum(1).flatten(1)
            sensitivity = (((pred[region]>0)&(pred[region]<1))*weights).sum(1).flatten(1)
            z = F.unfold(feat[:,:,top-1:-15,left-1:-15],3,stride=4).transpose(1,2)
            z = torch.cat([z,torch.ones_like(z[:,:,:1])],2)
            z = z*sensitivity[:,:,None]
            # Clean samples penalize movement away from the incumbent predictions.
            target[:2] = 0
            z = z.flatten(0,1)
            scene_g += (z.T @ z).double()
            scene_b += (z.T @ target.reshape(-1,1)).double()
            energy += target[2:].square().sum()
            count += target[2:].numel()
        gain = 1/(float(energy)/count+.00015)
        total_g += gain*scene_g
        total_b += gain*scene_b
    handle.remove()
    solution = R._solve(total_g,total_b,lam=.0004).float()
    final.weight.add_(.6*solution[:-1].reshape(1,final.in_channels,3,3))
    final.bias.add_(.6*solution[-1,0])
    new, old = eval_crops(orig,net,hrs[FIT:44]), eval_crops(orig,prior,hrs[FIT:44])
    changes = new['source model']-old['source model']
    keep = (changes.mean()>.004 and np.median(changes)>=0
            and new['bicubic'].mean()>-.65 and new['bicubic'].min()>-1.)
    print('ridge source changes',changes,'selected',bool(keep),flush=True)
    return net if keep else prior


def main():
    stage = 0
    if os.path.isfile(MARK):
        with open(MARK) as f:
            stage = int(f.read()) + 1
    if stage >= len(SCHEDULE):
        print('All scheduled stages complete.')
        return
    start = time.time()
    seed = 311 + 37 * stage
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    orig = R.load().to(memory_format=torch.channels_last)
    net = copy.deepcopy(orig)
    if stage:
        net.load_state_dict(torch.load(PATH,map_location='cpu',weights_only=True))
    hrs = [np.ascontiguousarray(a[:a.shape[0]//8*8,:a.shape[1]//8*8]) for a in R.fit_hr()]
    if SCHEDULE[stage] is None:
        chosen = calibrate_readout(orig, net, hrs)
        R.save(chosen, 'submission/edited.pt')
        with open(MARK,'w') as f:
            f.write(str(stage))
        return
    previous = copy.deepcopy(net) if stage >= 3 else None
    fit_images = hrs[:FIT]
    if stage >= 3:
        # Three more HR sampling phases. Render mild tone variations as new HR scenes.
        variants = []
        for k, (dy, dx) in enumerate([(2,1), (1,3), (3,2)]):
            for i, a in enumerate(hrs[:FIT]):
                h, w = a.shape[:2]
                v = a[dy:dy+((h-dy)//8)*8, dx:dx+((w-dx)//8)*8]
                if k == 2:
                    gamma = [.88,1.12,1.32][i%3]
                    v = R.to_img(R.to_t(v).pow(gamma))
                variants.append(v)
        fit_images = fit_images + variants
    fresh = stage >= 2
    data = [((_source_mean(a)[0] if fresh else tensor8(degrade(a))),
             tensor8(R.bicubic(a)),tensor8(a)) for a in fit_images]
    unpaired = stage in (4, 6)
    if unpaired:
        targets = [R.to_t(a) for a in R.targets()]
        fit_real = [targets[i] for i in (0,1,3,4,5,7,8)]
        test_real = [targets[i] for i in (2,6,9)]
        real_rng = np.random.RandomState(733)
    steps, lr, batch, size = SCHEDULE[stage]
    if stage == 0:
        params = list(net.model[0].parameters())+list(net.model[1].sub[:4].parameters())
        groups = [dict(params=params,lr_scale=1.)]
    else:
        params = list(net.parameters())
        front = {id(p) for layer in [net.model[0],net.model[1].sub[:6]] for p in layer.parameters()}
        groups = [dict(params=[p for p in params if id(p) in front],lr_scale=1.),
                  dict(params=[p for p in params if id(p) not in front],lr_scale=.55)]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(groups,lr=lr,fused=True)
    scaler = torch.amp.GradScaler('cuda',init_scale=256)
    luma = torch.tensor([.299,.587,.114],device=DEVICE).view(1,3,1,1)
    recent = []
    average = None
    average_count = 0
    for step in range(steps):
        rate = lr*(.12+.88*(1+np.cos(np.pi*step/steps))/2)
        for group in groups:
            group['lr'] = rate*group['lr_scale']
        x, c, h, nc = batches(data,rng,batch,size,fresh)
        with torch.autocast('cuda',dtype=torch.float16):
            target = prefix(orig,c) if stage==0 else orig(c[:nc])
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.float16):
            if stage == 0:
                diff = prefix(net,x).float() - target.float()
                loss = diff[:,:,3:-3,3:-3].abs().mean()
            else:
                pred = net(x).float()
                diff = (pred-h)[:,:,12:-12,12:-12]
                dy = (diff*luma).sum(1)
                energy = .78*dy.square().mean((1,2)) + .22*diff.square().mean((1,2,3))
                fidelity = torch.log1p(energy/.0002).mean()
                anchor = (pred[:nc]-target.float())[:,:,12:-12,12:-12]
                loss = fidelity + 7*anchor.abs().mean()
        if unpaired and step % (2 if stage==6 else 3) == 0:
            real = target_patches(fit_real,real_rng,size)
            if stage == 6:
                if real_rng.randint(2):
                    real = real.transpose(2,3)
                if real_rng.randint(2):
                    real = real.flip([2])
                if real_rng.randint(2):
                    real = real.flip([3])
            v = torch.randint(0,2,real.shape,device=DEVICE).float()*2-1
            with torch.enable_grad():
                loss = loss + (.62 if stage==6 else .36)*source_risk(net,real,v,True,stage==6)
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params,2.)
        scaler.step(opt)
        scaler.update()
        if stage >= 2 and step >= .8*steps and (step+1)%30 == 0:
            if average is None:
                average = [p.detach().clone() for p in params]
            else:
                torch._foreach_lerp_(average, params, 1/(average_count+1))
            average_count += 1
        recent.append(loss.detach())
        if (step+1)%100==0 or step+1==steps:
            print('stage',stage,'step',step+1,'loss',round(float(torch.stack(recent).mean()),5),
                  'seconds',round(time.time()-start,1),flush=True)
            recent=[]
        if step+1 in [150,steps//2] and stage==0:
            save(net)
    if average is not None:
        torch._foreach_copy_(params, average)
    metrics = eval_crops(orig,net,hrs[FIT:44])
    accept = True
    if previous is not None:
        prior = eval_crops(orig,previous,hrs[FIT:44])
        accept = (metrics['source model'].mean() >= prior['source model'].mean()
                  and metrics['bicubic'].mean() > -.65
                  and metrics['bicubic'].min() > -1.)
        if unpaired:
            before, after = test_risk(previous,test_real), test_risk(net,test_real)
            print('withheld target SURE prior/candidate',before,after,flush=True)
            accept = (metrics['source model'].mean() >= prior['source model'].mean()-.025
                      and metrics['bicubic'].mean() > -.65 and metrics['bicubic'].min() > -1.
                      and after.mean() < before.mean() and np.sum(after < before) >= 2)
            if stage == 6:
                before_y = test_risk(previous,test_real,True)
                after_y = test_risk(net,test_real,True)
                print('withheld mixed luma/RGB risks prior/candidate',before_y,after_y,flush=True)
                accept = accept and after_y.mean() < before_y.mean() and np.sum(after_y<before_y)>=2
        print('candidate selected', bool(accept), flush=True)
    if stage+1 == len(SCHEDULE):
        R.save(net if accept else previous, 'submission/edited.pt')
    elif accept:
        save(net)
    with open(MARK,'w') as f:
        f.write(str(stage))


if __name__ == '__main__':
    main()







