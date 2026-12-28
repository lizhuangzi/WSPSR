import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade


def data():
    images = [np.ascontiguousarray(a[:a.shape[0]//8*8, :a.shape[1]//8*8]) for a in R.fit_hr()]
    encode = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to("cuda").permute(2, 0, 1)
    return [(encode(h), encode(degrade(h)), encode(R.bicubic(h))) for h in images]


def validation(model, pairs):
    scores = []
    for hr, source, clean in pairs[38:]:
        im_scores = []
        for lr in (source, clean):
            h, w = lr.shape[1:]
            values = []
            for fy, fx in ((.18,.28),(.51,.73),(.77,.39)):
                y, x = int(fy*(h-96)), int(fx*(w-96))
                patch = lr[:,y:y+96,x:x+96][None].float()/255
                sr = model(patch.contiguous(memory_format=torch.channels_last))[0]
                gt = hr[:,4*y:4*(y+96),4*x:4*(x+96)].float()/255
                values.append(R.psnr_y(sr, gt, border=24))
            im_scores.append(np.mean(values))
        scores.append(im_scores)
    return np.array(scores)


def target_checks(model):
    tally = []
    for im in R.targets():
        h,w=im.shape[:2]
        y,x=(h-104)//2,(w-104)//2
        crop=im[y:y+104,x:x+104]
        lr=R.to_t(crop)
        sr=R.to_img(model(lr[None].contiguous(memory_format=torch.channels_last))[0])
        residual=R.to_t(degrade(sr))-lr
        lum=(residual*torch.tensor([.299,.587,.114], device='cuda')[:,None,None]).sum(0)[6:-6,6:-6]
        tally.append([float(lum.square().mean().sqrt()*255),float(lum.mean()*255)])
    return np.array(tally).mean(0)


def make_batch(pairs, rng, count, size, clean_count):
    xs, ys = [], []
    for j in range(count):
        hr, target, clean = pairs[rng.randint(38)]
        lr = clean if j < clean_count else target
        y,x = rng.randint(lr.shape[1]-size+1),rng.randint(lr.shape[2]-size+1)
        lo = lr[:,y:y+size,x:x+size]
        hi = hr[:,4*y:4*(y+size),4*x:4*(x+size)]
        t = rng.randint(8)
        if t&1: lo,hi = lo.transpose(1,2),hi.transpose(1,2)
        if t&2: lo,hi = lo.flip([1]),hi.flip([1])
        if t&4: lo,hi = lo.flip([2]),hi.flip([2])
        xs.append(lo)
        ys.append(hi)
    return [torch.stack(z).contiguous(memory_format=torch.channels_last).float()/255 for z in [xs,ys]]


def train(stage=0, steps=640, rate=0.00012, clean_count=4):
    torch.manual_seed(606+stage)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.RandomState(606+stage)
    os.makedirs('submission',exist_ok=True)
    pairs = data()
    model = R.load().to(memory_format=torch.channels_last)
    teacher = R.load().to(memory_format=torch.channels_last)
    avg = R.load().to(memory_format=torch.channels_last)
    path = 'submission/edited.pt'
    if stage:
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        avg.load_state_dict(model.state_dict())
    elif not os.path.exists(path):
        R.save(model,path)
    base = validation(teacher,pairs)
    initial = validation(avg,pairs) if stage else base
    best = (initial-base).mean(0)[0]
    print('base means', base.mean(0), 'initial gains',(initial-base).mean(0),'original target rmse,bias',target_checks(teacher), flush=True)
    model.requires_grad_(True)
    opt = torch.optim.Adam(model.parameters(),lr=rate,fused=True)
    lum = torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    start = time.time()
    ma,mp=list(avg.parameters()),list(model.parameters())
    for step in range(1,steps+1):
        lr = rate*(.16+.84*.5*(1+np.cos(np.pi*(step-1)/steps)))
        for g in opt.param_groups: g['lr']=lr
        x,y=make_batch(pairs,rng,12,40,clean_count)
        with torch.autocast('cuda',dtype=torch.float16):
            ref=teacher(x[:clean_count]).float()
        with torch.enable_grad():
            with torch.autocast('cuda',dtype=torch.float16):
                out=model(x)
            err=(out.float()-y)[:,:,12:-12,12:-12]
            lum_err=(err*lum).sum(1)
            rms=(lum_err.square().mean((1,2))+1e-5).sqrt().mean()
            anchor=(out[:clean_count].float()-ref)[:,:,12:-12,12:-12].abs().mean()
            loss=.58*rms+.42*err.abs().mean()+.18*anchor
        opt.zero_grad(set_to_none=True)
        loss.backward(torch.full_like(loss,128))
        grads=[p.grad for p in mp if p.grad is not None]
        torch._foreach_mul_(grads,1/128)
        torch.nn.utils.clip_grad_norm_(mp,1.)
        opt.step()
        if step%5==0:
            torch._foreach_lerp_(ma,mp,.12 if step<100 else .065)
        if step in (80,steps//2,steps):
            stats=validation(avg,pairs)-base
            mean=stats.mean(0)
            print(stage,step,'elapsed',round(time.time()-start,1),'gain',mean,'clean by image',stats[:,1].round(2),'target rmse,bias',target_checks(avg), flush=True)
            if mean[1] >= -.78 and mean[0] > best:
                best=mean[0]
                R.save(avg,path)
                print('saved',step,flush=True)
        elif step%100==0:
            print(stage,step,float(loss),round(time.time()-start,1),flush=True)
    print('selected gain',best,flush=True)



def alternative_source(hr, kind):
    rgb = hr.unsqueeze(0).float()
    t = torch.arange(32, device=rgb.device) - 15.5
    if kind == "gaussian":
        w = (-.5 * (t / 1.96).square()).exp()
        kernel = w[:, None] * w[None, :]
    elif kind == "disk":
        radius = (t[:, None].square()+t[None, :].square()).sqrt()
        kernel = (3.85-radius).clamp(0,1)
    else:
        j = torch.arange(-6,7,device=rgb.device)
        x = ((t[:,None]-j[None,:])/4).abs()
        cubic = (1.5*x**3-2.5*x**2+1)*(x<1)+(-.5*x**3+2.5*x**2-4*x+2)*((x>=1)&(x<2))
        w = cubic @ (-.5*(j/1.42).square()).exp()
        kernel = w[:,None]*w[None,:]
    kernel = kernel/kernel.sum()
    padded = F.pad(rgb,(14,14,14,14),mode="reflect")
    low = F.conv2d(padded,kernel.expand(3,1,-1,-1),stride=4,groups=3)
    return low[0].round().clamp(0,255).byte()


def training_mixture(pairs):
    # Reuse the nominal observations for six of eight source draws.
    nominal = pairs[:38]
    mixture = nominal * 6
    for name in ("prefilter","disk"):
        mixture += [(hr,alternative_source(hr,name),clean) for hr,_,clean in nominal]
    return mixture


def shifted_observations(pairs, vary_kernel=True):
    """Change the sampling grid's origin relative to each training photograph."""
    bank = []
    # All sixteen phases occur over the images, with eight observations per image.
    for phase in range(8):
        for i, (hr, target, clean) in enumerate(pairs[:38]):
            code = (2*phase + 5*i) % 16
            oy, ox = divmod(code, 4)
            height = ((hr.shape[1]-oy)//8)*8
            width = ((hr.shape[2]-ox)//8)*8
            crop = hr[:,oy:oy+height,ox:ox+width]
            arr = crop.permute(1,2,0).contiguous().cpu().numpy()
            def encode(a):
                return torch.from_numpy(np.ascontiguousarray(a)).cuda().permute(2,0,1)
            condition = (phase+3*i)%8
            if condition < 6 or not vary_kernel:
                lr = encode(degrade(arr))
            else:
                lr = alternative_source(crop, "prefilter" if condition==6 else "disk")
            bank.append((crop,lr,encode(R.bicubic(arr))))
    return bank


def ensemble_estimate(net, lr):
    total = None
    for op in range(8):
        x = lr[None]
        if op & 1:
            x = x.transpose(-1,-2)
        if op & 2:
            x = x.flip([-2])
        if op & 4:
            x = x.flip([-1])
        z = net(x.contiguous(memory_format=torch.channels_last))[0].clamp(0,1)
        if op & 4:
            z = z.flip([-1])
        if op & 2:
            z = z.flip([-2])
        if op & 1:
            z = z.transpose(-1,-2)
        if total is None:
            total = z.clone()
        else:
            total.add_(z)
    return total/8


def reproject(estimate, observation):
    sr = estimate
    for _ in range(3):
        residual = observation - R.to_t(degrade(R.to_img(sr)))
        update = F.interpolate(residual[None],scale_factor=4,mode="bicubic",align_corners=False)[0]
        sr = (sr+.8*update).clamp(0,1)
    return sr


def real_observations(net, pairs):
    # Set the projection strength using labeled proxy images and neighboring PSFs.
    candidates = (0., .5, 1.)
    scores = []
    for hr,src,_ in pairs[28:38]:
        h,w=src.shape[1:]
        y,x=(h-96)//2,(w-96)//2
        truth=hr[:,4*y:4*(y+96),4*x:4*(x+96)].float()/255
        row=[]
        for lr in (src,alternative_source(hr,"gaussian"),alternative_source(hr,"disk")):
            crop=lr[:,y:y+96,x:x+96].float()/255
            mean=ensemble_estimate(net,crop)
            projected=reproject(mean,crop)
            row.append([R.psnr_y(mean+v*(projected-mean),truth,24) for v in candidates])
        scores.append(row)
    control=np.array(scores).mean(0)
    gain=np.average(control,axis=0,weights=(2,1,1))
    gain[~np.all(control >= control[:,:1]-.03,axis=0)] = -np.inf
    strength=candidates[gain.argmax()]
    print("Projection controls [0, half, full] by kernel",control,"selected",strength,flush=True)
    pool=[]
    for im in R.targets()[:15]:
        lr=R.to_t(im)
        mean=ensemble_estimate(net,lr)
        pred=mean+strength*(reproject(mean,lr)-mean) if strength else mean
        label=R.to_img(pred)
        encode=lambda a: torch.from_numpy(np.ascontiguousarray(a)).cuda().permute(2,0,1)
        pool.append((encode(label),encode(im),encode(R.bicubic(label))))
    return pool


def paired_batch(pairs, rng, batch, size, clean_count, real_pool=None):
    inputs, labels, clean_inputs, sample_ids = [], [], [], []
    for j in range(batch):
        if real_pool is not None and j == batch-1:
            hr, target, clean = real_pool[rng.randint(len(real_pool))]
            image_id = 38
        else:
            index = rng.randint(len(pairs))
            hr, target, clean = pairs[index]
            image_id = index % 38
        y, x = rng.randint(clean.shape[1]-size+1), rng.randint(clean.shape[2]-size+1)
        patches = [a[:,y:y+size,x:x+size] for a in [target,clean]]
        patches.append(hr[:,4*y:4*(y+size),4*x:4*(x+size)])
        op = rng.randint(8)
        for k, p in enumerate(patches):
            if op & 1:
                p = p.transpose(1,2)
            if op & 2:
                p = p.flip([1])
            if op & 4:
                p = p.flip([2])
            patches[k] = p
        source_patch, clean_patch, hr_patch = patches
        inputs.append(clean_patch if j < clean_count else source_patch)
        labels.append(hr_patch)
        clean_inputs.append(clean_patch)
        sample_ids.append(image_id)
    convert = lambda a: torch.stack(a).contiguous(memory_format=torch.channels_last).float()/255
    return convert(inputs), convert(labels), convert(clean_inputs), sample_ids


def mse_by_image(net, pairs, lum):
    values = []
    for hr, source, clean in pairs[:38]:
        two = []
        for lr in [source, clean]:
            h, w = lr.shape[1:]
            errors = []
            for fy, fx in ((.15,.41),(.43,.78),(.62,.13),(.86,.57)):
                y,x=int(fy*(h-72)),int(fx*(w-72))
                inp=lr[:,y:y+72,x:x+72].unsqueeze(0).float()/255
                gt=hr[:,4*y:4*(y+72),4*x:4*(x+72)].float()/255
                pred=net(inp.contiguous(memory_format=torch.channels_last))
                error=((pred-gt)*lum).sum(1)[:,16:-16,16:-16]
                errors.append(error.square().mean())
            two.append(torch.stack(errors).mean())
        values.append(torch.stack(two))
    return torch.stack(values).clamp(min=.00018,max=.008)


def refine(stage, steps, size, batch, clean_count, rate):
    path = 'submission/edited.pt'
    torch.manual_seed(606+stage)
    rng=np.random.RandomState(606+stage)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    pairs=data()
    teacher=R.load().to(memory_format=torch.channels_last)
    model=R.load().to(memory_format=torch.channels_last)
    avg=R.load().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    avg.load_state_dict(model.state_dict())
    base=validation(teacher,pairs)
    baseline=validation(avg,pairs)-base
    best=baseline.mean(0)[0]
    anchor_weight, oracle_weight = .15, .10
    if stage == 4 and baseline[:,1].mean() > -.45:
        clean_count = 1
        anchor_weight, oracle_weight = .06, .06
    print("Clean samples and distillation weights",clean_count,anchor_weight,oracle_weight,flush=True)
    lum=torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    image_mse=mse_by_image(avg,pairs,lum)
    real_pool = None
    if stage == 4:
        R.save(avg, 'work/before_real.pt')
        source_pairs = shifted_observations(pairs)
        real_pool = real_observations(avg,pairs)
        image_mse = torch.cat([image_mse,image_mse.median(0).values[None]],0)
    elif stage == 2:
        source_pairs = training_mixture(pairs)
    else:
        source_pairs = pairs[:38]
    print('refine',stage,'initial gains',baseline.mean(0),'target rmse,bias',target_checks(avg),flush=True)
    model.requires_grad_(True)
    opt=torch.optim.Adam(model.parameters(),lr=rate,fused=True)
    ma,mp=list(avg.parameters()),list(model.parameters())
    start=time.time()
    for step in range(1,steps+1):
        x,y,bc,indices=paired_batch(source_pairs,rng,batch,size,clean_count,real_pool)
        domains=torch.zeros(batch,dtype=torch.long,device='cuda')
        domains[:clean_count]=1
        norm=image_mse[indices,domains]
        with torch.autocast('cuda',dtype=torch.float16):
            oracle=teacher(bc).float()[:,:,16:-16,16:-16]
        with torch.enable_grad():
            with torch.autocast('cuda',dtype=torch.float16):
                pred=model(x)
            out=pred.float()[:,:,16:-16,16:-16]
            error=out-y[:,:,16:-16,16:-16]
            mse=(error*lum).sum(1).square().mean((1,2))
            weighted=.018*(mse/norm).mean()
            oracle_error=(out-oracle).abs()
            loss=(.34*weighted+.38*(mse+1e-5).sqrt().mean()+.28*error.abs().mean()
                  +anchor_weight*oracle_error[:clean_count].mean()+oracle_weight*oracle_error[clean_count:].mean())
        for g in opt.param_groups:
            g['lr']=rate*(.10+.90*.5*(1+np.cos(np.pi*(step-1)/steps)))
        opt.zero_grad(set_to_none=True)
        loss.backward(torch.full_like(loss,128))
        torch._foreach_mul_([p.grad for p in mp],1/128)
        torch.nn.utils.clip_grad_norm_(mp,1.)
        opt.step()
        if step%5==0:
            torch._foreach_lerp_(ma,mp,.060)
        if step in (steps//3,2*steps//3,steps):
            stats=validation(avg,pairs)-base
            gain=stats.mean(0)
            print('refine',stage,step,'seconds',round(time.time()-start,1),'gain',gain,'clean by image',stats[:,1].round(3),'target',target_checks(avg),flush=True)
            if gain[1]>=-.78 and gain[0]>best:
                best=gain[0]
                R.save(avg,path)
                print('saved',stage,step,flush=True)
        elif step%250==0:
            print('refine',stage,step,'loss',round(float(loss),5),'seconds',round(time.time()-start,1),flush=True)


def calibrate_head():
    """Fit a common RGB correction to the final convolution using training pixels."""
    torch.manual_seed(931)
    rng=np.random.RandomState(931)
    pairs=data()
    net=R.load().to(memory_format=torch.channels_last)
    teacher=R.load().to(memory_format=torch.channels_last)
    path="submission/edited.pt"
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    base=validation(teacher,pairs)
    original=validation(net,pairs)
    lum=torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    per_image=mse_by_image(net,pairs,lum)
    conv=net.model[10]
    cache={}
    hook=conv.register_forward_pre_hook(lambda module,args: cache.update(z=args[0]))
    G,B=R._new(conv.in_channels,1)
    for i,(hr,source,clean) in enumerate(pairs[:38]):
        for j in range(12):
            ordinary=(j%3==0)
            lr=clean if ordinary else source
            y,x=rng.randint(lr.shape[1]-80+1),rng.randint(lr.shape[2]-80+1)
            patch=lr[:,y:y+80,x:x+80][None].float()/255.
            truth=hr[:,4*y:4*(y+80),4*x:4*(x+80)][None].float()/255.
            sr=net(patch.contiguous(memory_format=torch.channels_last))
            pred=sr.clamp(0,1)
            if ordinary:
                truth=.60*truth+.40*teacher(patch).clamp(0,1)
            residual=((truth-pred)*lum).sum(1)
            slope=(((sr>0)&(sr<1)).float()*lum).sum(1)
            # Sample one phase of the HR lattice, cycling the phase by patch.
            a,b=16+rng.randint(4),16+rng.randint(4)
            ys=slice(a,304,4);xs=slice(b,304,4)
            D=F.unfold(cache['z'][:,:,a-1:305,b-1:305],3,stride=4)[0].T
            sl=slope[0,ys,xs].reshape(-1,1)
            D=torch.cat([D,torch.ones_like(sl)],1)*sl
            res=residual[0,ys,xs].reshape(-1,1)
            weight=.0008/per_image[i,int(ordinary)]
            G+=(D.T@D).double()*weight
            B+=(D.T@res).double()*weight
    hook.remove()
    weight0,bias0=conv.weight.clone(),conv.bias.clone()
    best=original.mean(0)[0]
    choice=None
    for lam in (.0001,.001,.01):
        sol=R._solve(G,B,lam)
        for alpha in (.5,1.):
            conv.weight.copy_(weight0+alpha*sol[:-1,0].reshape(1,conv.in_channels,3,3).float())
            conv.bias.copy_(bias0+alpha*sol[-1,0].float())
            v=validation(net,pairs)
            diff=(v-base).mean(0)
            print('head',lam,alpha,'gain',diff,'delta vs previous',(v-original).mean(0),flush=True)
            if diff[1]>=-.78 and v.mean(0)[0]>best+.002:
                best=v.mean(0)[0];choice=(lam,alpha)
                R.save(net,path)
    print('head selection',choice,flush=True)


def specialize():
    """Measure the trade-off along a source-only update from the protected fit."""
    path = "submission/edited.pt"
    torch.manual_seed(761)
    rng = np.random.RandomState(761)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    original = R.load().to(memory_format=torch.channels_last)
    safe = R.load().to(memory_format=torch.channels_last)
    safe.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    R.save(safe, "work/pre_expert.pt")
    expert = R.load().to(memory_format=torch.channels_last)
    ema = R.load().to(memory_format=torch.channels_last)
    expert.load_state_dict(safe.state_dict())
    ema.load_state_dict(safe.state_dict())
    pairs = data()
    bank = shifted_observations(pairs, vary_kernel=False)
    base = validation(original,pairs)
    safe_scores = validation(safe,pairs)
    lum = torch.tensor([.299,.587,.114],device="cuda")[None,:,None,None]
    scale = mse_by_image(safe,pairs,lum)[:,0]
    expert.requires_grad_(True)
    params, mean_params = list(expert.parameters()), list(ema.parameters())
    opt = torch.optim.Adam(params,lr=.000040,fused=True)
    steps = 1100
    start = time.time()
    for step in range(1,steps+1):
        x,y,_,ids = paired_batch(bank,rng,12,48,0)
        with torch.enable_grad():
            with torch.autocast("cuda",dtype=torch.float16):
                prediction = expert(x)
            e = (prediction.float()-y)[:,:,16:-16,16:-16]
            mse = (lum*e).sum(1).square().mean((1,2))
            loss = .50*.018*(mse/scale[ids]).mean()+.32*(mse+1e-5).sqrt().mean()+.18*e.abs().mean()
        for group in opt.param_groups:
            group["lr"] = .000040*(.1+.9*.5*(1+np.cos(np.pi*(step-1)/steps)))
        opt.zero_grad(set_to_none=True)
        loss.backward(torch.full_like(loss,128))
        torch._foreach_mul_([p.grad for p in params],1/128)
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        if step%5==0:
            torch._foreach_lerp_(mean_params,params,.065)
        if step%275==0:
            print("Source-only",step,"seconds",round(time.time()-start,1),flush=True)
    expert.requires_grad_(False)
    best = safe_scores.mean(0)[0]
    best_mix = 0.
    # These models have identical features at the start of this short continuation.
    # Interpolation makes the clean-input cost directly measurable at each strength.
    for fraction in (.25,.5,.75,1.):
        for p,q,r in zip(expert.parameters(),safe.parameters(),ema.parameters()):
            p.copy_(torch.lerp(q,r,fraction))
        scores = validation(expert,pairs)
        gains = scores-base
        print("Expert mix",fraction,"relative gains",gains.mean(0),"change from safe",
              (scores-safe_scores).mean(0),"worst ordinary",gains[:,1].min(),flush=True)
        if (gains.mean(0)[1]>=-.70 and gains[:,1].min()>=min(-1.8,(safe_scores-base)[:,1].min()-.4)
                and scores.mean(0)[0]>best+.003):
            best = scores.mean(0)[0]
            best_mix = fraction
            R.save(expert,path)
    print("Selected source-only weight fraction",best_mix,flush=True)



def main():
    # Each segment is independently repeatable from the previous saved weights.
    progress = "work/aperture_fit_phase.txt"
    stage = 0
    if os.path.exists(progress):
        with open(progress, encoding="ascii") as f:
            stage = int(f.read().strip())
    start = time.time()
    while stage < 6:
        if stage == 0:
            train()
        elif stage == 1:
            refine(1, 2100, 48, 12, 3, .000080)
        elif stage == 2:
            refine(2, 1800, 64, 8, 2, .000048)
        elif stage == 3:
            calibrate_head()
        elif stage == 4:
            refine(4, 2400, 56, 10, 2, .000043)
        else:
            specialize()
        stage += 1
        with open(progress + ".new", "w", encoding="ascii") as f:
            f.write(str(stage))
        os.replace(progress + ".new", progress)
        if stage < 6 and time.time()-start + (230,580,650,135,850,370)[stage] > 1230:
            print("Saved segment. Run adapt.py again to continue at segment", stage, flush=True)
            return
    print("Completed all weight edits.", flush=True)



def audit_result():
    """Check the saved file against whole reserved images and all real inputs."""
    torch.set_num_threads(1)
    original = R.load().to(memory_format=torch.channels_last)
    edited = R.load().to(memory_format=torch.channels_last)
    path = "submission/edited.pt"
    edited.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    datasets = []
    for h in R.fit_hr()[38:]:
        h = np.ascontiguousarray(h[:h.shape[0]//8*8, :h.shape[1]//8*8])
        datasets.append((h, degrade(h), R.bicubic(h)))
    color = datasets[0][0][0,0].copy()
    for height,width in ((8,8), (8,24), (32,16)):
        flat = np.broadcast_to(color, (height,width,3)).copy()
        low = degrade(flat)
        assert low.shape == (height//4,width//4,3) and low.dtype == np.uint8
        assert np.all(low == color)
    print("Small-input shape, dtype and constant-color checks passed", flush=True)
    print("Full-image luminance PSNR [source before/after, bicubic before/after]", flush=True)
    rows = []
    for i, (hr, source, clean) in enumerate(datasets, start=38):
        gt = R.to_t(hr)
        row = []
        for lr in (source, clean):
            inp = R.to_t(lr)[None].contiguous(memory_format=torch.channels_last)
            row.extend(R.psnr_y(net(inp)[0], gt) for net in (original, edited))
        rows.append(row)
        print(i, np.round(row, 3), flush=True)
    scores = np.array(rows)
    print("Full-image means", scores.mean(0), "deltas", scores[:,1::2]-scores[:,::2], flush=True)
    change = scores[:,1::2]-scores[:,::2]
    print("Mean, worst and best image gains",change.mean(0),change.min(0),change.max(0),flush=True)
    target_profile = R.profile(R.targets())
    synthetic_profile = R.profile([lr for _,lr,_ in datasets])
    bands = ["lum_spectrum_"+str(j) for j in range(1,7)]
    print("Target and held-out model mean band powers",
          [round(target_profile[k].mean(),3) for k in bands],
          [round(synthetic_profile[k].mean(),3) for k in bands],flush=True)
    real_rows = []
    luminance = torch.tensor([.299,.587,.114], device="cuda")[:,None,None]
    for im in R.targets():
        lr = R.to_t(im)
        inp = lr[None].contiguous(memory_format=torch.channels_last)
        row = []
        for net in (original, edited):
            reconstructed = R.to_img(net(inp)[0])
            error = ((R.to_t(degrade(reconstructed))-lr)*luminance).sum(0)[4:-4,4:-4]*255
            row.extend((float(error.square().mean().sqrt()),float(error.mean())))
        real_rows.append(row)
    print("Real-image reprojection [original RMS,bias,edited RMS,bias]", np.round(real_rows,3), flush=True)
    print("Real-image mean", np.mean(real_rows,0), flush=True)
    real = np.array(real_rows)
    print("Real inputs with lower reprojection RMS",int((real[:,2]<real[:,0]).sum()),
          "of",len(real),"last five means",real[15:].mean(0),flush=True)
    # Hold the labels and sample locations fixed for the two alternative PSFs.
    # Derive a separate clean-input edge stress test from the reserved photographs.
    stress = []
    for hr,_,_ in datasets:
        rgb = R.to_t(hr)
        gt = (rgb*255).round().byte()
        contour = ((rgb*luminance).sum(0)*5).round().mul(51).byte().expand(3,-1,-1)
        lineart = contour.permute(1,2,0).contiguous().cpu().numpy()
        views = [(gt, alternative_source(gt,"gaussian")),
                 (gt, alternative_source(gt,"disk")),
                 (contour, torch.from_numpy(R.bicubic(lineart)).cuda().permute(2,0,1))]
        row = []
        for view_index, (label, low) in enumerate(views):
            height,width=low.shape[1:]
            values = []
            for fy,fx in ((.18,.28),(.51,.73),(.77,.39)):
                y,x=int((height-96)*fy),int((width-96)*fx)
                inp=low[:,y:y+96,x:x+96][None].float()/255
                truth=label[:,4*y:4*(y+96),4*x:4*(x+96)].float()/255
                values.append([R.psnr_y(net(inp.contiguous(memory_format=torch.channels_last))[0],truth,24)
                               for net in (original,edited)])
            if view_index == 2:
                # A flat patch can have zero error. Pool its MSE with the other patches first.
                relative_mse = np.power(10., -np.asarray(values)/10.).mean(0)
                row.append([float(-10*np.log10(q)) if q > 0 else np.inf for q in relative_mse])
            else:
                row.append(np.mean(values,0))
        stress.append(row)
    s=np.array(stress)
    print("Alternate Gaussian and disk means",s[:,:2].mean(0),flush=True)
    contour=s[:,2]
    finite=np.isfinite(contour).all(1)
    print("Contour means on finite scenes",contour[finite].mean(0),
          "paired finite deltas",contour[finite,1]-contour[finite,0],
          "identically perfect scenes",np.isposinf(contour).all(1).sum(),flush=True)
    print("Strictly loaded",len(edited.state_dict()),"tensors occupying",os.path.getsize(path),"bytes",flush=True)



if __name__ == "__main__":
    main()
    with open("work/aperture_fit_phase.txt", encoding="ascii") as f:
        if int(f.read()) == 6:
            audit_result()
