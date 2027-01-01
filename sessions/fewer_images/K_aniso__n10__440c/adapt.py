"""Adapt the supplied RRDB and save its ordinary state dict."""
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import resolve as R
from degrade import degrade, _project

SEED = 272

STAGES = [(1400, 48, 9.e-5, 5), (2100, 64, 5.e-5, 5), (1500, 64, 2.8e-5, 6)]


def orient(x, mode):
    if mode & 1:
        x = x.flip((-1,))
    if mode & 2:
        x = x.flip((-2,))
    if mode & 4:
        x = x.transpose(-1,-2)
    return x


def byte_tensor(im):
    return torch.from_numpy(np.ascontiguousarray(im)).cuda().permute(2,0,1)


def cubic_weights():
    x = (torch.arange(16, device='cuda', dtype=torch.float32) - 7.5).abs() / 4
    w = torch.where(x <= 1, 1.5*x**3-2.5*x**2+1, -.5*x**3+2.5*x**2-4*x+2)
    w = w / w.sum()
    return (w[:,None] * w[None,:])[None,None]


def hard_variant(hr, mode, rng):
    """Generate ordinary HR examples with a range of native resolutions and contrasts."""
    x = hr.float()
    n, _, side, _ = x.shape
    if mode in (1, 2, 3):
        scale_y = rng.uniform(1.3, 4.5)
        scale_x = scale_y if mode == 1 else rng.uniform(1.2, 5.0)
        small = F.interpolate(x, size=(round(side/scale_y), round(side/scale_x)),
                              mode='bilinear', align_corners=False, antialias=True)
        interp = 'bilinear' if rng.rand() < .4 else 'bicubic'
        enlarged = F.interpolate(small, size=(side+8, side+8), mode=interp, align_corners=False)
        dy, dx = rng.randint(9, size=2)
        x = enlarged[:,:,dy:dy+side,dx:dx+side]
    if mode in (2, 3):
        # Oblique texture is a hard clean negative for a directional-blur detector.
        angle = np.deg2rad(rng.uniform(-45.,45.))
        cs, sn = .78*np.cos(angle), .78*np.sin(angle)
        affine = x.new_tensor([[cs,-sn,0.],[sn,cs,0.]]).expand(n,-1,-1)
        grid = F.affine_grid(affine, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode='bicubic', padding_mode='reflection', align_corners=False)
    if mode in (3, 4):
        # Place original texture in lower-contrast regions. Draw colors from the crop.
        sample = hr[:,:,::8,::8].float().flatten(2)
        idx = sample.mean(1).argmax(1)
        color = sample.gather(2,idx[:,None,None].expand(-1,3,1))[:,:,:,None]
        if rng.rand() < .5:
            color = .5*color + .5*color.mean(1,keepdim=True)
        contrast = x.new_tensor(rng.uniform(.09,.60,(n,1,1,1)))
        x = contrast*x + (1.-contrast)*color
    return x.round().clamp_(0,255).byte()


def mine_clean(net, teacher, hrs, patch, kernel):
    rng = np.random.RandomState(1492)
    side = (patch+6)*4
    pool = []
    lum = kernel.new_tensor([.299,.587,.114])[None,:,None,None]
    for image in hrs:
        for mode in range(5):
            candidates, scores = [], []
            for _ in range(3):
                batch = []
                for _ in range(6):
                    y = rng.randint(image.shape[1]-side+1)
                    x = rng.randint(image.shape[2]-side+1)
                    batch.append(orient(image[:,y:y+side,x:x+side],rng.randint(8)))
                hr = hard_variant(torch.stack(batch),mode,rng)
                low = F.conv2d(hr.float()[:,:,2:,2:].reshape(-1,1,side-2,side-2),kernel,stride=4)
                lr = low.reshape(6,3,patch+2,patch+2)[:,:,1:1+patch,1:1+patch].round().clamp_(0,255)/255.
                lr = lr.contiguous(memory_format=torch.channels_last)
                with torch.autocast('cuda',dtype=torch.float16):
                    original = teacher(lr).float()
                    current = net(lr).float()
                truth = hr[:,:,12:-12,12:-12].float()/255.
                deviation = ((current-original)*lum).sum(1,keepdim=True)
                irreducible = ((original-truth)*lum).sum(1,keepdim=True)
                rms = lambda u: F.avg_pool2d(u[:,:,16:-16,16:-16].square(),32,32).sqrt()
                risk = (rms(deviation)/(rms(irreducible)+.003)).flatten(1)
                scores.append(risk.mean(1)+.25*risk.amax(1))
                candidates.append(hr)
            # Keep diversity across scene and augmentation families.
            best = torch.cat(scores).topk(3).indices
            pool.extend(torch.cat(candidates)[best].unbind(0))
    print('mined clean training patches', len(pool), flush=True)
    return pool




def make_batch(hrs, rng, patch, n_clean, kernel, smooth_clean=False, replay=None):
    # Three extra LR pixels on each side supply real HR context for both resamplers.
    batch, ext = 12, patch + 6
    side = 4 * ext
    crops = []
    for _ in range(batch):
        h = hrs[rng.randint(len(hrs))]
        y = rng.randint(h.shape[1]-side+1)
        x = rng.randint(h.shape[2]-side+1)
        crops.append(orient(h[:,y:y+side,x:x+side], rng.randint(8)))
    hr = torch.stack(crops)
    if rng.rand() < .65:
        # Vary the original exposure and channel gains before simulating either instrument.
        power = torch.tensor(rng.uniform(.80,1.24,(batch,1,1,1)),device='cuda',dtype=torch.float32)
        gain = torch.tensor(rng.uniform(.80,1.17,(batch,1,1,1))*rng.uniform(.94,1.06,(batch,3,1,1)),device='cuda',dtype=torch.float32)
        hr = ((hr.float()/255.).pow(power)*gain*255).round().clamp_(0,255).byte()
    if smooth_clean:
        # Distil the teacher on oversampled scenes too. Such images can have a very
        # small reference error even in regions with appreciable contrast.
        factor = int(rng.choice([2,3,4]))
        low = F.interpolate(hr[:2].float(),size=(side//factor,side//factor),
                            mode='bilinear',align_corners=False,antialias=True)
        smooth = F.interpolate(low,size=(side,side),mode='bicubic',align_corners=False)
        hr[:2] = smooth.round().clamp_(0,255).byte()
    if replay is not None:
        for j in range(3):
            hr[j].copy_(replay[rng.randint(len(replay))])
    hr_float = hr.float()/255
    # Valid convolution starts at center 7.5. Removing another LR pixel yields center 11.5;
    # use an HR offset of two to align the first retained LR center at 13.5.
    clean = F.conv2d(hr.float()[:,:,2:,2:].reshape(-1,1,side-2,side-2),kernel,stride=4)
    clean = clean.view(batch,3,ext-4,ext-4)[:,:,1:1+patch,1:1+patch].round().clamp_(0,255)/255.
    src_hr = hr[n_clean:].permute(0,2,3,1).reshape(-1,side,3).contiguous().cpu().numpy()
    degraded = byte_tensor(degrade(src_hr)).reshape(3,batch-n_clean,ext,ext).permute(1,0,2,3)
    source = degraded[:,:,3:-3,3:-3].float()/255.
    inp = torch.cat([clean[:n_clean],source]).contiguous(memory_format=torch.channels_last)
    return inp,hr_float[:,:,12:-12,12:-12],clean


def validate(net, hrs):
    lum = torch.tensor([65.481,128.553,24.966],device='cuda')[None,:,None,None]
    values=[]
    for h in hrs:
        b = R.bicubic(h)
        d = degrade(h)
        row=[]
        for im in [b,d]:
            hh,ww = im.shape[:2]
            patches, refs = [], []
            for cy,cx in [(.22,.22),(.22,.78),(.50,.50),(.78,.22),(.78,.78)]:
                y,x=round((hh-96)*cy),round((ww-96)*cx)
                patches.append(byte_tensor(im[y:y+96,x:x+96]))
                refs.append(byte_tensor(h[4*y:4*(y+96),4*x:4*(x+96)]))
            with torch.autocast('cuda',dtype=torch.float16):
                out=net(torch.stack(patches).float().contiguous(memory_format=torch.channels_last)/255)
            diff=(out.float().clamp(0,1)*255).round()-torch.stack(refs).float()
            mse=((diff*lum/255).sum(1)[:,32:-32,32:-32]).square().mean()
            row.append(float(10*torch.log10(255**2/mse)))
        values.append(row)
    return np.array(values)


def train(net, teacher, hrs, valid, baseline, index, settings):
    steps, patch, rate, n_clean = settings
    rng = np.random.RandomState(SEED + index)
    if index:
        torch.manual_seed(SEED + index)
    observations = [byte_tensor(im) for j, im in enumerate(R.targets()) if j not in (3, 8)] if index else []
    params = list(net.parameters())
    for p in params:
        p.requires_grad_(True)
    # This training-only readout encourages intermediate features to encode local blur evidence.
    probe = nn.Conv2d(64,1,1).cuda()
    tap = []

    opt = torch.optim.Adam([{'params':params,'lr':rate},{'params':probe.parameters(),'lr':.0008}],foreach=True)
    ema = [p.detach().clone() for p in params]
    scaler = torch.amp.GradScaler('cuda', init_scale=256)
    w = torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    kernel = cubic_weights()
    replay = mine_clean(net, teacher, hrs, patch, kernel) if index == 2 else None
    hook = net.model[1].register_forward_hook(lambda mod, args, out: tap.append(out))
    start = time.time()
    for step in range(1,steps+1):
        decay = .14 + .86*(1+np.cos(np.pi*(step-1)/steps))*.5
        opt.param_groups[0]['lr'] = rate*decay
        opt.param_groups[1]['lr'] = .0008*decay
        inp,truth,clean = make_batch(hrs,rng,patch,n_clean,kernel, smooth_clean=bool(index == 1 and rng.rand()<.65), replay=replay)
        with torch.autocast('cuda',dtype=torch.float16):
            teacher_pred = teacher(clean[:n_clean].contiguous(memory_format=torch.channels_last)).float()
        if observations:
            real_patches = []
            for _ in range(2):
                frame = observations[rng.randint(len(observations))]
                y = rng.randint(frame.shape[1] - patch + 1)
                x = rng.randint(frame.shape[2] - patch + 1)
                real = frame[:, y:y+patch, x:x+patch]
                if rng.rand() < .5:
                    real = real.flip((-1,-2))
                real_patches.append(real)
            real_lr = torch.stack(real_patches).float() / 255.
            inp = torch.cat((inp, real_lr)).contiguous(memory_format=torch.channels_last)
        strip = lambda z: z[:,:,12:-12,12:-12]
        teacher_err = ((strip(teacher_pred-truth[:n_clean])*w).sum(1).square().mean((1,2))+.000001).sqrt()
        protect_wt = (.034/(teacher_err+.004)).clamp(.5,4.)
        if index:
            protect_wt = (.032/(teacher_err+.0025)).clamp(.5,7.)
        with torch.enable_grad():
            tap.clear()
            with torch.autocast('cuda',dtype=torch.float16):
                sr = net(inp)
                logits = probe(F.avg_pool2d(tap[0][:,:,3:-3,3:-3],9,6))
            domain = torch.ones_like(logits,dtype=torch.float32)*.97
            domain[:n_clean]=.03
            disc = F.binary_cross_entropy_with_logits(logits.float(),domain)
            diff=strip(sr[:len(truth)].float()-truth)
            y_err=((diff*w).sum(1).square().mean((1,2))+.002**2).sqrt()
            photo=.72*y_err.mean()+.28*diff.abs().mean()
            anchor=strip(sr[:n_clean].float()-teacher_pred)
            if index:
                anchor = sr[:n_clean].float() - teacher_pred
            clean_err=((anchor*w).sum(1).square().mean((1,2))+.001**2).sqrt()
            protect=((.8*clean_err+.2*anchor.abs().mean((1,2,3)))*protect_wt).mean()
            if index:
                protect += .12 * (clean_err * protect_wt).amax()
            if index == 2:
                delta_y = (anchor*w).sum(1,keepdim=True)
                reference_y = ((teacher_pred-truth[:n_clean])*w).sum(1,keepdim=True)
                local_dev = (F.avg_pool2d(delta_y.square(),32,32)+.000001).sqrt()
                local_ref = (F.avg_pool2d(reference_y.square(),32,32)+.000001).sqrt()
                normalized = local_dev * (.028/(.003+local_ref)).clamp(.4,7.)
                protect = .55*protect + .45*normalized.mean() + .04*normalized.amax()
            loss=photo+.42*protect+.008*disc
            if observations:
                # Enforce the reliable spatial measurement on real LR. Subtracting a local
                # mean reduces dependence on the inferred global response curve.
                error = (_project(sr[len(truth):].float().clamp(0,1)) - real_lr)[:,:,4:-4,4:-4]
                highpass = error[:,:,3:-3,3:-3] - F.avg_pool2d(error,7,1)
                cycle = (highpass.abs() - .5/255).clamp_min(0).mean()
                loss = loss + .22 * cycle
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params,1.)
        scaler.step(opt);scaler.update()
        torch._foreach_lerp_(ema,[p.detach() for p in params],max(.018,1./step))
        if step==50 or step%300==0 or step==steps:
            print('stage',index,'step',step,'fit',round(photo.item(),4),'anchor',round(protect.item(),4),'domain',round(disc.item(),3),'seconds',round(time.time()-start,1),flush=True)
        if step==100 or step%500==0:
            R.save(net,'submission/edited.pt')
    hook.remove()
    for p,e in zip(params,ema):
        p.data.copy_(e)
        p.requires_grad_(False)
    R.save(net,'submission/edited.pt')
    scores=validate(net,valid)
    print('stage',index,'absolute',scores.round(3),'delta',(scores-baseline).round(3),'mean delta',(scores-baseline).mean(0).round(3),flush=True)


def main(start_stage=0):
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    hrs=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()]
    # Verify that the fast, valid training convolution is aligned with the supplied resize.
    crop = hrs[0][:256,:256]
    ck = cubic_weights()
    fast = F.conv2d(byte_tensor(crop)[:,None,2:,2:].float(),ck,stride=4)[:,0,1:59,1:59]
    ref = byte_tensor(R.bicubic(crop))[:,3:61,3:61]
    delta = (fast.round().clamp(0,255)-ref).abs()
    print('bicubic agreement, max and mean DN',delta.max().item(),delta.mean().item(),flush=True)
    assert delta.max() <= 1 and delta.mean() < .002
    tiny = degrade(np.full((8,16,3),128,np.uint8))
    assert tiny.shape == (2,4,3) and tiny.dtype == np.uint8
    train_hr=[byte_tensor(h) for h in hrs[:38]]
    valid=hrs[38:]
    net=R.load().to(memory_format=torch.channels_last)
    teacher=R.load().to(memory_format=torch.channels_last)
    Path('submission').mkdir(exist_ok=True)
    baseline=validate(teacher,valid)
    print('baseline mean',baseline.mean(0).round(3),flush=True)
    if start_stage:
        net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    for i,stage in enumerate(STAGES):
        if i < start_stage:
            continue
        train(net,teacher,train_hr,valid,baseline,i,stage)


if __name__=='__main__':
    main()








