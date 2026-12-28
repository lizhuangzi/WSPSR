"""Run once for each training stage from the case directory."""
import os
from pathlib import Path
import numpy as np
import torch
import resolve as R
from degrade import degrade, _sample, _kernel

STAGES = [
    # steps, peak learning rate, LR patch side, batch size, bicubic count, teacher weight
    (3000, 1.3e-4, 40, 10, 2, .20),
    (3200, 7.0e-5, 48, 10, 2, .18),
    (2600, 4.0e-5, 56, 10, 2, .20),
]

def tensor(image):
    return torch.from_numpy(np.ascontiguousarray(image)).to("cuda").permute(2,0,1)

def orient(image, code):
    if code & 1:
        image = image.transpose(-2,-1)
    if code & 2:
        image = image.flip((-1,))
    if code & 4:
        image = image.flip((-2,))
    return image

def luminance(x):
    return .299*x[:,0] + .587*x[:,1] + .114*x[:,2]

def make_data():
    training, validation = [], []
    for i,image in enumerate(R.fit_hr()):
        image = np.ascontiguousarray(image[:image.shape[0]//8*8,:image.shape[1]//8*8])
        hr, clean = tensor(image), tensor(R.bicubic(image))
        if i < 40:
            # Store only LR arrays for augmented orientations. Apply the same
            # orientation to a small HR crop later, without duplicating the HR set.
            variants = []
            for code in range(8):
                oriented = orient(hr,code)[None].float()
                low = _sample(oriented,_kernel(oriented.device)).round().clamp(0,255).byte()[0]
                # Return to original coordinates to simplify indexing small crops.
                if code & 4:
                    low = low.flip((-2,))
                if code & 2:
                    low = low.flip((-1,))
                if code & 1:
                    low = low.transpose(-2,-1)
                variants.append(low.contiguous())
            training.append((hr,clean,variants))
        else:
            src=tensor(degrade(image))
            for fy,fx in [(0,0),(.17,.78),(.49,.47),(.82,.16),(1,1)]:
                n=80
                y,x=int(fy*(src.shape[1]-n)),int(fx*(src.shape[2]-n))
                validation.append((hr[:,4*y:4*(y+n),4*x:4*(x+n)],src[:,y:y+n,x:x+n],clean[:,y:y+n,x:x+n]))
    return training,validation

def draw_crop(pairs, rng, size):
    idx = rng.randint(len(pairs))
    code = rng.randint(8)
    _, clean, _ = pairs[idx]
    y = rng.randint(clean.shape[1] - size + 1)
    x = rng.randint(clean.shape[2] - size + 1)
    return idx, code, y, x

def crop_pair(pairs, spec, size, ordinary):
    idx, code, y, x = spec
    hr, clean, sources = pairs[idx]
    low = clean if ordinary else sources[code]
    xs = orient(low[:, y:y+size, x:x+size], code)
    ys = orient(hr[:, 4*y:4*(y+size), 4*x:4*(x+size)], code)
    return xs, ys

def stack_crops(crops):
    return [torch.stack(v).float().div_(255).contiguous(memory_format=torch.channels_last)
            for v in zip(*crops)]

def get_batch(pairs, rng, n, batch, clean_count, hard=None):
    crops = []
    for j in range(batch):
        spec = hard[rng.randint(len(hard))] if j == 0 and hard is not None else draw_crop(pairs, rng, n)
        crops.append(crop_pair(pairs, spec, n, j < clean_count))
    return stack_crops(crops)

@torch.no_grad()
def difficult_bicubic(pairs, model, teacher, size):
    rng = np.random.RandomState(8421)
    ranked = [[] for _ in pairs]
    for _ in range(256):
        specs = [draw_crop(pairs, rng, size) for j in range(16)]
        x, hr = stack_crops([crop_pair(pairs, spec, size, True) for spec in specs])
        with torch.autocast("cuda", dtype=torch.float16):
            student = model(x).float()
            ref = teacher(x).float()
        def mse(pred):
            return luminance(pred-hr)[:,8:-8,8:-8].square().mean((1,2)) + (1/255)**2
        ratios = (mse(student) / mse(ref)).tolist()
        for ratio, spec in zip(ratios, specs):
            ranked[spec[0]].append((ratio, spec))
    # Draw from the highest relative errors within each training scene.
    return [spec for scene in ranked for _, spec in sorted(scene, reverse=True)[:max(1, len(scene)//4)]]

@torch.no_grad()
def evaluate(model,val):
    rows=[]
    for hr,source,clean in val:
        x=torch.stack([source,clean]).float().div_(255).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda",dtype=torch.float16):
            out=model(x)
        err=luminance((out.float().clamp(0,1)*255).round()/255-hr[None].float()/255)*(219/255)
        rows.append(err[:,4:-4,4:-4].square().mean((1,2)))
    return (-10*torch.stack(rows).reshape(-1,5,2).mean(1).log10()).cpu().numpy()

def run_stage(stage):
    import time
    start=time.monotonic()
    steps,rate,patch,batch,clean_count,teacher_weight=STAGES[stage]
    torch.manual_seed(2327+stage)
    rng=np.random.RandomState(1717+stage)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    os.makedirs("submission",exist_ok=True)
    os.makedirs("work",exist_ok=True)
    train,val=make_data()
    original=R.load().to(memory_format=torch.channels_last)
    model=R.load().to(memory_format=torch.channels_last)
    ref_scores=evaluate(original,val)
    path="submission/edited.pt"
    if stage == 0 and not Path(path).exists():
        R.save(original, path)
    if stage>0:
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    best=evaluate(model,val)[:,0].mean() if stage>0 else ref_scores[:,0].mean()
    print("start",stage,"reference scores",ref_scores.mean(0),"best",best,flush=True)
    averaged = None
    if stage == 2:
        import copy
        averaged = copy.deepcopy(model).requires_grad_(False)
    hard = difficult_bicubic(train, model, original, patch) if stage == 2 else None
    model.requires_grad_(True)
    optim=torch.optim.Adam(model.parameters(),lr=rate,fused=True)
    scaler=torch.amp.GradScaler("cuda",init_scale=512)
    kernel=_kernel(torch.device("cuda"))
    checkpoints={80,steps//4,steps//2,3*steps//4,steps}
    for step in range(1,steps+1):
        optim.param_groups[0]["lr"]=rate*(.12+.88*.5*(1+np.cos(np.pi*(step-1)/steps)))
        x,hr=get_batch(train,rng,patch,batch,clean_count,hard if step % 2 == 0 else None)
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
            clean_prediction=original(x[:clean_count].contiguous(memory_format=torch.channels_last)).float()
        optim.zero_grad(set_to_none=True)
        with torch.enable_grad():
            with torch.autocast("cuda",dtype=torch.float16):
                out=model(x).float()
            residual=(out-hr)[:,:,8:-8,8:-8]
            luma=(luminance(residual).square().mean((1,2))+1e-6).sqrt()
            rgb=residual.abs().mean((1,2,3))
            anchor=luminance((out[:clean_count]-clean_prediction)[:,:,8:-8,8:-8])
            anchor=(anchor.square().mean((1,2))+1e-6).sqrt()
            if stage > 0:
                teacher_error = luminance((clean_prediction-hr[:clean_count])[:,:,8:-8,8:-8])
                reference_rmse = (teacher_error.square().mean((1,2))+1e-6).sqrt()
                anchor = anchor*(.030/reference_rmse).clamp(.65,2.75)
            anchor=anchor.mean()
            consistency=_sample(out[clean_count:],kernel)-x[clean_count:]
            cycle=(luminance(consistency)[:,3:-3,3:-3].square().mean((1,2))+1.e-6).sqrt().mean()
            loss=(.75*luma+.25*rgb).mean()+teacher_weight*anchor+.08*cycle
            scaler.scale(loss).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        scaler.step(optim)
        scaler.update()
        if averaged is not None and step % 5 == 0:
            with torch.no_grad():
                torch._foreach_lerp_(list(averaged.parameters()), list(model.parameters()), .025)
        if step%250==0:
            print("progress",stage,step,round(time.monotonic()-start,1),round(float(loss),5),flush=True)
        if step in checkpoints:
            candidate=averaged if averaged is not None else model
            scores=evaluate(candidate,val)
            delta=scores-ref_scores
            print("validation",stage,step,"mean scores",scores.mean(0),"mean changes",delta.mean(0),"changes by scene",np.round(delta,3).tolist(),flush=True)
            if scores[:,0].mean()>best and delta[:,1].mean()>-.70 and np.quantile(delta[:,1],.1)>-1.30:
                R.save(candidate,path)
                best=scores[:,0].mean()
                print("saved",stage,step,flush=True)

def real_check(forward):
    base=R.load().to(memory_format=torch.channels_last)
    edit=R.load().to(memory_format=torch.channels_last)
    edit.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    data=[]
    for img in R.targets():
        x=R.to_t(img)
        rows=[]
        for fy,fx in [(.24,.18),(.54,.77),(.81,.42)]:
            y = int(fy * (x.shape[1] - 88))
            col = int(fx * (x.shape[2] - 88))
            a = x[:, y:y+88, col:col+88][None]
            vals=[]
            for net in (base,edit):
                with torch.autocast('cuda',dtype=torch.float16):
                    sr=net(a.contiguous(memory_format=torch.channels_last))[0].float()
                estimate=R.to_t(forward(R.to_img(sr)))
                d=(estimate-a[0])[:,6:-6,6:-6]
                vals.extend([float((.299*d[0]+.587*d[1]+.114*d[2]).square().mean()),float((sr.clamp(0,1).mean()-a.mean())*255)])
            rows.append(vals)
        data.append(np.mean(rows,0))
    a=np.stack(data)
    print('target cycle dB base/edit',(-10*np.log10(a[:,[0,2]].clip(1e-12))).mean(0),'per image delta',np.round(10*np.log10(a[:,0]/a[:,2]),2),'mean color-level change',a[:,[1,3]].mean(0),flush=True)

def restoration_fingerprint(forward):
    base=R.load().to(memory_format=torch.channels_last)
    edit=R.load().to(memory_format=torch.channels_last)
    edit.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    def diagonal(x):
        y=.299*x[0]+.587*x[1]+.114*x[2]
        p=y.unfold(0,48,16).unfold(1,48,16).reshape(-1,48,48)
        w=torch.hann_window(48,device='cuda')
        windowed = (p - p.mean((-1, -2), keepdim=True)) * w[:, None] * w
        power = (torch.fft.fft2(windowed).abs() * 255).square()
        c = torch.fft.ifft2((power + 8).log()).real
        return float((c[:,1,1]-c[:,1,-1]).mean())
    for label,images in [('real',[(tgt,None) for tgt in R.targets()]),('generic',[(forward(h),R.bicubic(h)) for h in R.fit_hr()[40:]])]:
        stats=[]
        for im,canonical in images:
            row=[]
            for fy,fx in [(0.2,.22),(.5,.76),(.8,.41)]:
                n=112
                y = int(fy * (im.shape[0] - n))
                x = int(fx * (im.shape[1] - n))
                patch=R.to_t(im[y:y+n,x:x+n])
                values=[diagonal(patch[:,8:-8,8:-8])]
                for net in (base,edit):
                    with torch.autocast('cuda',dtype=torch.float16):
                        out=net(patch[None].contiguous(memory_format=torch.channels_last))[0].float()
                    low=R.to_t(R.bicubic(R.to_img(out)))
                    values.append(diagonal(low[:,8:-8,8:-8]))
                if canonical is not None:
                    values.append(diagonal(R.to_t(canonical[y+8:y+n-8,x+8:x+n-8])))
                row.append(values)
            stats.append(np.mean(row,0))
        print('diagonal before / original SR / edited SR / known clean if available',label,np.mean(stats,0),'standard errors',np.std(stats,0)/len(stats)**.5,flush=True)

def tiled(net,x):
    _,h,w=x.shape
    sr=torch.empty(3,4*h,4*w,device=x.device)
    for y in range(0,h,160):
        for i in range(0,w,160):
            yy, xx = min(h, y + 160), min(w, i + 160)
            y0, x0 = max(0, y - 32), max(0, i - 32)
            y1, x1 = min(h, yy + 32), min(w, xx + 32)
            patch=x[:,y0:y1,x0:x1][None].contiguous(memory_format=torch.channels_last)
            pred=net(patch)[0]
            sr[:,4*y:4*yy,4*i:4*xx]=pred[:,4*(y-y0):4*(yy-y0),4*(i-x0):4*(xx-x0)]
    return sr
def audit():
    base=R.load().to(memory_format=torch.channels_last)
    edit=R.load().to(memory_format=torch.channels_last)
    path="submission/edited.pt"
    state=torch.load(path,map_location="cpu",weights_only=True)
    orig=base.state_dict()
    same_keys = list(orig) == list(state)
    same_layout = all(orig[k].shape == v.shape and orig[k].dtype == v.dtype for k, v in state.items())
    finite = all(torch.isfinite(v.cuda()).all().item() for v in state.values())
    print("keys shapes dtypes", same_keys, same_layout, "finite", finite, "bytes", os.path.getsize(path), flush=True)
    assert same_keys and same_layout and finite
    edit.load_state_dict(state,strict=True)
    del state
    # FP32 with cuDNN TF32 disabled to check the actual exported weights.
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    data, profile = [], []
    for i,h in enumerate(R.fit_hr()[40:]):
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        obs=degrade(h)
        assert obs.dtype==np.uint8 and obs.shape==(h.shape[0]//4,h.shape[1]//4,3)
        if i==0:
            assert np.array_equal(obs,degrade(h))
            sample=R.to_t(obs)[:,:128,:192]
            a=tiled(edit,sample)
            b=edit(sample[None])[0]
            print("tile consistency check",float((a-b).abs().max()),flush=True)
        profile.append(obs)
        scores=[]
        for lr in (obs,R.bicubic(h)):
            x=R.to_t(lr)
            for net in (base,edit):
                scores.append(R.psnr_y(tiled(net,x),R.to_t(h)))
        data.append(scores)
        print("full scene",i+40,np.round(scores,3),flush=True)
    a=np.array(data)
    print("full means",a.mean(0),"deltas",np.round(a[:,[1,3]]-a[:,[0,2]],3).tolist(),flush=True)
    delta=a[:,[1,3]]-a[:,[0,2]]
    print("ranges",delta.min(0),delta.max(0),"SE",delta.std(0,ddof=1)/np.sqrt(len(delta)),flush=True)
    ps, ts = R.profile(profile), R.profile(R.targets())
    for k in ('lum_spectrum_3','lum_spectrum_6','fine_noise','fine_corr_red_green','fine_corr_green_blue','chroma_high_vs_lum','levels_used','value_high'):
        print("held-out LR profiles",k,ps[k].mean(),ts[k].mean(),flush=True)
    real_check(degrade)

@torch.no_grad()
def calibrate_output():
    """Fit a shared RGB correction to luminance residual at the last convolution."""
    train, val = make_data()
    net = R.load().to(memory_format=torch.channels_last)
    teacher = R.load().to(memory_format=torch.channels_last)
    path = "submission/edited.pt"
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    before, original = evaluate(net,val), evaluate(teacher,val)
    best = before[:,0].mean()
    conv = net.model[10]
    weight, bias = conv.weight.clone(), conv.bias.clone()
    channels = conv.in_channels
    width = channels * 9 + 1
    gram = torch.zeros(width,width,device="cuda",dtype=torch.float64)
    rhs = torch.zeros(width,1,device="cuda",dtype=torch.float64)
    features = []
    handle = conv.register_forward_pre_hook(lambda layer, args: features.append(args[0]))
    rng = np.random.RandomState(31051)
    torch.manual_seed(31051)
    try:
        for _ in range(128):
            x,hr = get_batch(train,rng,48,6,2)
            with torch.autocast("cuda",dtype=torch.float16):
                pred = net(x).float()
                anchor = teacher(x[:2].contiguous(memory_format=torch.channels_last)).float()
            z = features.pop().float()
            target = hr.clone()
            target[:2] = .5*target[:2] + .5*anchor
            residual = luminance(target-pred)
            rms = (luminance(hr-pred)[:,8:-8,8:-8].square().mean((1,2)) + .0001).sqrt()
            for j in range(len(x)):
                y = torch.randint(8,z.shape[2]-8,(512,),device="cuda")
                col = torch.randint(8,z.shape[3]-8,(512,),device="cuda")
                neighborhood = torch.stack([z[j,:,y+dy,col+dx] for dy in (-1,0,1) for dx in (-1,0,1)],1)
                design = neighborhood.reshape(channels*9,-1).T
                design = torch.cat([design,torch.ones((len(y),1),device="cuda")],1).double()
                scaled = design / rms[j].clamp(.012,.10)
                gram.add_(design.T @ scaled)
                rhs.add_(scaled.T @ residual[j,y,col,None].double())
    finally:
        handle.remove()
    ridge = .003*gram.diagonal()[:-1].mean()
    gram.diagonal()[:-1].add_(ridge)
    sol = torch.linalg.solve(gram,rhs).float().flatten()
    # The addition is equal in all three channels, preserving their differences.
    for gain in (.5,1.):
        conv.weight.copy_(weight + gain*sol[:-1].reshape(1,channels,3,3))
        conv.bias.copy_(bias + gain*sol[-1])
        scores = evaluate(net,val)
        clean = scores[:,1]-original[:,1]
        print("output fit",gain,"versus uncalibrated",(scores-before).mean(0),"clean versus original",clean.mean(),flush=True)
        if (scores[:,0].mean()>best+.01 and clean.mean()>-.70
                and np.quantile(clean,.1)>-1.30 and (scores-before)[:,1].mean()>-.06):
            R.save(net,path)
            best = scores[:,0].mean()
            print("saved output fit",gain,flush=True)

@torch.no_grad()
def registration_check():
    """Sensitivity of held-out PSNR to a one-HR-pixel sampling error."""
    base = R.load().to(memory_format=torch.channels_last)
    edit = R.load().to(memory_format=torch.channels_last)
    edit.load_state_dict(torch.load("submission/edited.pt",map_location="cpu",weights_only=True))
    shifts = [(0,0),(-1,0),(1,0),(0,-1),(0,1)]
    by_scene = []
    for image in R.fit_hr()[40:]:
        hr = R.to_t(image)
        patches = []
        for fy,fx in [(.21,.17),(.48,.74),(.78,.4)]:
            n=352
            y=4*int(fy*(hr.shape[1]-n-8)/4)+4
            x=4*int(fx*(hr.shape[2]-n-8)/4)+4
            gt=hr[:,y:y+n,x:x+n]
            inputs=[hr[:,y+dy:y+n+dy,x+dx:x+n+dx] for dy,dx in shifts]
            low=_sample(torch.stack(inputs)*255,_kernel(hr.device)).round().clamp(0,255)/255
            scores=[]
            for model in (base,edit):
                with torch.autocast("cuda",dtype=torch.float16):
                    pred=model(low.contiguous(memory_format=torch.channels_last)).float()
                err=luminance((pred.clamp(0,1)*255).round()/255-gt[None])*(219/255)
                scores.append(err[:,12:-12,12:-12].square().mean((1,2)))
            patches.append(torch.stack(scores))
        by_scene.append(-10*torch.stack(patches).mean(0).log10())
    avg=torch.stack(by_scene).mean(0).cpu().numpy()
    print("one-pixel sensitivity (dy,dx)",shifts,"original",np.round(avg[0],3),"edited",np.round(avg[1],3),"gain",np.round(avg[1]-avg[0],3),flush=True)

def main():
    marker=Path("work/adapt_next_stage.txt")
    stage=int(marker.read_text()) if marker.exists() else 0
    if stage<len(STAGES):
        run_stage(stage)
        marker.write_text(str(stage+1))
        if stage + 1 == len(STAGES):
            calibrate_output()
            audit()
            restoration_fingerprint(degrade)
            registration_check()
    elif stage == len(STAGES):
        audit()
        restoration_fingerprint(degrade)
        registration_check()

if __name__=="__main__":
    main()

