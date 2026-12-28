"""Adapt x4 RRDB weights using real-source spectral restoration targets and clean SR pairs."""
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R

DEVICE = "cuda"
Y = torch.tensor([.299, .587, .114], device=DEVICE).view(1, 3, 1, 1)
OFFSETS = [(a, b) for a in range(3) for b in range(-2, 3) if a > 0 or b > 0]
SCALES = [(.18, .28), (.30, .39), (.40, .49), (.50, .58), (.58, .69)]
CANON = [(0, 0), (1, 0), (0, 1), (1, 1)]
STEPS = 950

def tensor(im):
    return torch.from_numpy(np.ascontiguousarray(im)).to(DEVICE).permute(2, 0, 1)

def luma(x):
    return (x * Y).sum(1, keepdim=True)

def spectral_image(x):
    y = luma(x)[0, 0]
    tiles = F.unfold(y[None, None], 64, stride=32)[0].T.reshape(-1, 64, 64)
    window = torch.hann_window(64, device=DEVICE)
    p = torch.fft.fft2((tiles - tiles.mean((1, 2), keepdim=True)) * (window[:, None]*window)).abs().square()
    f = torch.fft.fftfreq(64, device=DEVICE)
    radial = torch.hypot(f[:, None], f)
    energy = p[:, (radial > .07) & (radial < .2)].mean(1)
    mask = energy >= energy.median()
    return p[mask].clamp_min(1e-8).log10().mean(0)

def basis(height, width):
    fy = torch.fft.fftfreq(height, device=DEVICE)[:, None]
    fx = torch.fft.fftfreq(width, device=DEVICE)[None, :]
    return torch.stack([1 - (2*math.pi*(a*fy + b*fx)).cos() for a,b in OFFSETS], -1)

def calibrate(refs, source):
    # Fit only the increase in power wanted in an observed LR target.
    delta = torch.stack([spectral_image(x[None].float()/255) for x in refs]).mean(0)
    delta -= torch.stack([spectral_image(x[None].float()/255) for x in source]).mean(0)
    f = torch.fft.fftfreq(64, device=DEVICE)
    radius = torch.hypot(f[:, None], f)
    angle = torch.atan2(f[:, None], f[None, :]).rad2deg().remainder(180)
    b = basis(64, 64)
    A, d, weights = [], [], []
    for theta in range(0, 180, 15):
        direction = ((angle-theta+90).remainder(180)-90).abs() < 11.25
        low = (radius>.07) & (radius<.17) & direction
        for lo, hi in SCALES:
            band = (radius>lo) & (radius<hi) & direction
            if band.sum().item() < 6:
                continue
            A.append(b[band].mean(0) - b[low].mean(0))
            d.append(delta[band].mean() - delta[low].mean())
            weights.append(1. if hi<.5 else .5)
    A, d = torch.stack(A).double(), torch.stack(d).double()
    w = torch.tensor(weights, device=DEVICE, dtype=A.dtype)
    # 2 log10 amplitude equals log10 power. Use a smooth symmetric, DC-preserving gain.
    ridge = torch.tensor([.24*(a*a+b*b) for a,b in OFFSETS], dtype=A.dtype, device=DEVICE)
    coef = torch.linalg.solve(A.T @ (A*w[:, None]) + ridge.diag(), A.T @ (w*d)).float()
    print('power correction coefficients', coef.cpu().numpy().round(4), flush=True)
    return coef

def restore_observation(x, coef):
    # This maps actual target LR to a sharpened view of itself at the SAME size.
    p = 12
    z = F.pad(x, (p,p,p,p), mode="reflect")
    log_power = basis(*z.shape[-2:]) @ coef
    gain = torch.pow(10., .5*.95*log_power).clamp(.86,2.1)
    corrected = torch.fft.ifft2(torch.fft.fft2(z)*gain).real[..., p:-p, p:-p]
    return corrected.clamp(0,1)

def ensemble(net, x, views=4):
    vals = []
    for trans, flip in CANON[:views]:
        v = x.transpose(-1,-2) if trans else x
        if flip:
            v = v.flip((-1,))
        with torch.autocast("cuda", dtype=torch.float16):
            z = net(v.contiguous(memory_format=torch.channels_last)).float()
        if flip:
            z = z.flip((-1,))
        vals.append(z.transpose(-1,-2) if trans else z)
    return torch.stack(vals).mean(0)

def make_teacher_pairs(net, source, coef):
    pairs = []
    for x in source:
        corrected = restore_observation(x[None].float()/255, coef)
        pseudo = ensemble(net, corrected)
        pairs.append((x, (pseudo[0].clamp(0,1)*255).round().byte()))
    return pairs

def source_pair(im):
    h = im[:im.shape[0]//4*4,:im.shape[1]//4*4]
    return tensor(R.bicubic(h)), tensor(h)

def get_patch(pair, side, rng, real=False):
    x, y = pair
    H,W = x.shape[-2:]
    r,c = rng.randint(0,H-side+1),rng.randint(0,W-side+1)
    x, y = x[:,r:r+side,c:c+side], y[:,4*r:4*(r+side),4*c:4*(c+side)]
    if real:
        if rng.randint(2):
            x, y = x.flip((1,2)), y.flip((1,2))
    else:
        if rng.randint(2):
            x, y = x.transpose(1,2), y.transpose(1,2)
        for dim in [1,2]:
            if rng.randint(2):
                x,y=x.flip((dim,)), y.flip((dim,))
    return x,y

def train(net, generic, internal, native):
    rng = np.random.RandomState(97823)
    # Frozen early features feed two trainable terminal RRDBs, trunk merge, and x4 head.
    trainable = []
    for module in [*net.model[1].sub[21:],net.model[3],net.model[6],net.model[8],net.model[10]]:
        for param in module.parameters():
            param.requires_grad_(True)
            trainable.append(param)
    optimizer = torch.optim.Adam(trainable, lr=5e-5)
    scaler = torch.amp.GradScaler('cuda',init_scale=256)
    losses = []
    start = time.time()
    for step in range(1,STEPS+1):
        lr = 5e-5 * min(1.,step/20) * (.08+.92*(1+math.cos(math.pi*(step-1)/STEPS))/2)
        optimizer.param_groups[0]['lr'] = lr
        batch=[]
        for group,count,real in [(generic,4,False),(internal,1,False),(native,5,True)]:
            batch.extend(get_patch(group[rng.randint(len(group))],44,rng,real) for _ in range(count))
        X = torch.stack([s for s,_ in batch]).float().div_(255).contiguous(memory_format=torch.channels_last)
        T = torch.stack([t for _,t in batch]).float().div_(255)
        with torch.enable_grad(), torch.autocast("cuda",dtype=torch.float16):
            sr = net(X).float()
            residual=(sr-T)[...,20:-20,20:-20]
            ey=luma(residual)
            loss=(ey.square().mean((1,2,3))+1e-6).sqrt().mean() + .35*(residual.square()+2e-6).sqrt().mean()
        optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable,1.)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))
        if step%100==0 or step==STEPS:
            print('training',step,'loss',round(np.mean(losses),5),'seconds',round(time.time()-start),flush=True)
            losses=[]
        if step in (150,500):
            R.save(net,'submission/edited.pt')
    for param in trainable:
        param.requires_grad_(False)
    R.save(net,'submission/edited.pt')

def infer(net,x):
    # One whole image, with native boundary conditions.
    return net(x[None].contiguous(memory_format=torch.channels_last))[0]

def yscore(net,pairs):
    return np.array([R.psnr_y(infer(net,x.float()/255),y.float()/255) for x,y in pairs])

def angle_gap(x):
    p=spectral_image(x)
    f=torch.fft.fftfreq(64,device=DEVICE); r=torch.hypot(f[:,None],f)
    ang=torch.atan2(f[:,None],f[None,:]).rad2deg().remainder(180)
    vals=[]
    for direction in [30,120]:
        mask=((ang-direction+90).remainder(180)-90).abs()<18
        vals.append(p[mask&(r>.40)&(r<.49)].mean()-p[mask&(r>.07)&(r<.17)].mean())
    return float(vals[0]-vals[1])

def bounded_view(x, coef):
    raw = restore_observation(x,coef)
    hi = F.max_pool2d(x,5,1,2)
    lo = -F.max_pool2d(-x,5,1,2)
    extent = hi-lo
    confidence = ((luma(extent)*255-2)/8).clamp(0,1)
    allowance = .06*extent
    return x + confidence*(raw.clamp(min=lo-allowance,max=hi+allowance)-x)

def byte_image(x):
    return x.clamp(0,1).mul(255).round().byte()

def refined_pairs(original, native, coef):
    pairs = []
    for x in native:
        v = x[None].float()/255
        clean = bounded_view(v,coef)
        sr = ensemble(original,clean)
        span = F.max_pool2d(luma(v),5,1,2) + F.max_pool2d(-luma(v),5,1,2)
        flat = (1-(span*255-1)/3).clamp(0,1)
        flat = F.interpolate(flat,size=sr.shape[-2:],mode='bilinear',align_corners=False)
        smooth = F.interpolate(v,size=sr.shape[-2:],mode='bicubic',align_corners=False)
        target = byte_image(sr + flat*(smooth-sr))[0]
        pairs.append((x, byte_image(clean[0]), target))
    return pairs

def patches(items,y_id,side,rng,mode):
    # First elements are LR observations. Items at y_id and beyond have 4x resolution.
    H,W = items[0].shape[-2:]
    row,col = rng.randint(H-side+1),rng.randint(W-side+1)
    flip_y,flip_x = rng.randint(2,size=2) if mode=='clean' else [rng.randint(2)]*2
    transpose = mode=='clean' and rng.randint(2)
    result=[]
    for i,t in enumerate(items):
        s=4 if i>=y_id else 1
        a=t[:,s*row:s*(row+side),s*col:s*(col+side)]
        if transpose:
            a=a.transpose(1,2)
        if flip_y:
            a=a.flip((1,))
        if flip_x:
            a=a.flip((2,))
        result.append(a)
    return result

def refine(net,original,fit,internal,native,coef,steps=2300):
    rng = np.random.RandomState(486725)
    observed=refined_pairs(original,native,coef)
    regular=[]
    for x,hr in fit+internal:
        with torch.autocast('cuda',dtype=torch.float16):
            pred=original(x[None].float().div(255).contiguous(memory_format=torch.channels_last)).float()[0]
        regular.append((x,hr,byte_image(pred)))
    params=[]
    for module in [*net.model[1].sub[16:],net.model[3],net.model[6],net.model[8],net.model[10]]:
        for p in module.parameters():
            p.requires_grad_(True)
            params.append(p)
    opt=torch.optim.Adam(params,lr=3e-5)
    scaler=torch.amp.GradScaler('cuda',init_scale=256)
    losses=[]
    start=time.time()
    for step in range(1,steps+1):
        lr=3e-5*min(1.,step/35)*(.08+.92*(1+math.cos(math.pi*(step-1)/steps))/2)
        opt.param_groups[0]['lr']=lr
        labs=[]; xs=[]; truth=[]; originals=[]
        for j in range(4):
            index=rng.randint(len(fit)) if j<3 else rng.randint(len(regular))
            x,t,ref=patches(regular[index],1,48,rng,'clean')
            xs.append(x); truth.append(t); originals.append(ref)
        for j in range(5):
            x,corrected,t=patches(observed[rng.randint(len(observed))],2,48,rng,'native')
            xs.append(x); truth.append(t)
            if j<2:
                labs.append((corrected,t))
        for x,t in labs:
            xs.append(x); truth.append(t)
        X=torch.stack(xs).float().div_(255).contiguous(memory_format=torch.channels_last)
        T=torch.stack(truth).float().div_(255)[...,20:-20,20:-20]
        teacher=torch.stack(originals).float().div_(255)[...,20:-20,20:-20]
        # Increase fidelity pressure where the original was already accurate.
        difficulty=luma(teacher-T[:4]).square().mean((1,2,3)).sqrt()
        weights=(.028/(difficulty+.004)).clamp(.6,2.)
        with torch.enable_grad(), torch.autocast('cuda',dtype=torch.float16):
            out=net(X).float()[...,20:-20,20:-20]
            diff=out-T
            rmse=(luma(diff).square().mean((1,2,3))+2e-6).sqrt()
            rgb=(diff.square()+2e-6).sqrt().mean((1,2,3))
            dist=rmse+.35*rgb
            anchor=(luma(out[:4]-teacher).square().mean((1,2,3))+3e-6).sqrt()
            loss=(.29*(weights*(dist[:4]+.60*anchor)).mean()
                +.63*dist[4:9].mean()+.08*dist[9:].mean())
            scaled=scaler.scale(loss)
        opt.zero_grad(set_to_none=True)
        scaled.backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params,1.)
        scaler.step(opt)
        scaler.update()
        losses.append(float(loss))
        if step%250==0 or step==steps:
            print('refinement',step,'loss',round(np.mean(losses),5),'seconds',round(time.time()-start),flush=True)
            losses=[]
        if step in [750,1500]:
            R.save(net,'work/refine_progress.pt')
    for p in params:
        p.requires_grad_(False)
    if os.path.exists('work/refine_progress.pt'):
        os.remove('work/refine_progress.pt')


def design_rows(features, side, phase=None):
    # Each LR location supplies the 576 coefficients of one linear output equation.
    h,w = features.shape[-2:]
    padded=F.pad(features,(1,1,1,1))
    shifts=[]
    for dy in range(3):
        for dx in range(3):
            v=padded[...,dy:dy+h,dx:dx+w]
            if phase is None:
                v=F.interpolate(v,size=(side,side),mode='bicubic',align_corners=False,antialias=True)
            else:
                v=v[...,phase[0]::4,phase[1]::4]
            shifts.append(v)
    design=torch.stack(shifts,2).flatten(1,2)[0,:,6:-6,6:-6].flatten(1).T
    return torch.cat((design,torch.ones_like(design[:,:1])),1)

def accumulate(system,Z,residual):
    y=residual[0,:,6:-6,6:-6].flatten(1).T
    system[0].add_((Z.T@Z).double())
    system[1].add_((Z.T@y).double())

def readout_polish(net, original, fit, native, coef):
    # Project final-layer features through an ordinary bicubic reduction to constrain
    # the LR-scale content. The source-side labels come from real LR observations.
    low = R._new(64,3)
    stable_source = R._new(64,3)
    ordinary = R._new(64,3)
    tracked=[]
    hook=net.model[10].register_forward_pre_hook(lambda mod,ins:tracked.append(ins[0]))
    rng=np.random.RandomState(706)
    samples=4
    side=68
    try:
        for i,x in enumerate(native):
            goal=bounded_view(x[None].float()/255,coef)
            for k in range(samples):
                r,c=rng.randint(x.size(1)-side+1),rng.randint(x.size(2)-side+1)
                xx=x[None,:,r:r+side,c:c+side].float()/255
                out=net(xx)
                z=tracked.pop()
                down=F.interpolate(out,size=(side,side),mode='bicubic',align_corners=False,antialias=True)
                residual=goal[...,r:r+side,c:c+side]-down
                accumulate(low,design_rows(z,side),residual)
                phase=(k,(i+k)%4)
                accumulate(stable_source,design_rows(z,side,phase),torch.zeros_like(residual))
        for i,(x,hr) in enumerate(fit):
            for k in range(samples):
                r,c=rng.randint(x.size(1)-side+1),rng.randint(x.size(2)-side+1)
                xx=x[None,:,r:r+side,c:c+side].float()/255
                target=hr[None,:,4*r:4*(r+side),4*c:4*(c+side)].float()/255
                out=net(xx)
                z=tracked.pop()
                ref=original(xx)
                phase=(k,(i+k)%4)
                residual=.72*(ref-out)+.18*(target-out)
                accumulate(ordinary,design_rows(z,side,phase),residual[...,phase[0]::4,phase[1]::4])
    finally:
        hook.remove()
    gram,cross=R._new(64,3)
    for (gg,bb),weight in [(low,1.),(stable_source,.14),(ordinary,.40)]:
        n=gg[-1,-1].item()
        gram+=weight*gg/n
        cross+=weight*bb/n
    update=R._solve(gram,cross,.0004)
    return update


def edge_numbers(img):
    y=luma(img)[0,0]*255
    vals=[]
    for p in (y,y.T):
        z=F.unfold(p[None,None],(3,9),stride=(2,1))[0].T.reshape(-1,3,9)
        d=z[:,1,1:]-z[:,1,:-1]; a=z[:,1,-2:].mean(1)-z[:,1,:2].mean(1)
        ok=(a.abs()>30)&(d[:,3].abs()>=d.abs().amax(1))&((z[:,0]-z[:,2]).abs().amax(1)<.45*a.abs())&(d[:,0].abs()<.12*a.abs())&(d[:,-1].abs()<.12*a.abs())
        sharp=d[ok,3]/a[ok]
        vals.append(float(sharp.median()) if len(sharp)>3 else np.nan)
    return vals



def spatial_metrics(sr, lr, reduced):
    horizontal, vertical = edge_numbers(reduced)
    ylr = luma(lr)
    hi = F.max_pool2d(ylr, 5, 1, 2)
    lo = -F.max_pool2d(-ylr, 5, 1, 2)
    flat = F.interpolate(((hi - lo) * 255 < 5).float(), scale_factor=4, mode="nearest").bool()
    high = F.interpolate(hi, scale_factor=4, mode="nearest")
    low = F.interpolate(lo, scale_factor=4, mode="nearest")
    ysr = luma(sr)
    overshoot = torch.maximum(ysr - high, low - ysr)
    highpass = ysr - F.avg_pool2d(F.pad(ysr, (1, 1, 1, 1), mode="reflect"), 3, 1)
    return [horizontal, vertical, float((overshoot > .03).float().mean() * 100),
            float(highpass[flat].abs().mean() * 255)]

def add_readout_examples(net, gram, cross, pairs, locations):
    features = []
    hook = net.model[10].register_forward_pre_hook(lambda module, inputs: features.append(inputs[0]))
    try:
        for x, target in pairs:
            for fy, fx in locations:
                row = int((x.shape[-2] - 64) * fy)
                col = int((x.shape[-1] - 64) * fx)
                crop = x[None, :, row:row+64, col:col+64].float() / 255
                truth = target[:, 4*row:4*row+256, 4*col:4*col+256].float() / 255
                pred = net(crop)
                feature = features.pop()[:, :, 12:-12, 12:-12].contiguous()
                R._gram(gram, cross, feature, (truth-pred[0])[:, 12:-12, 12:-12])
    finally:
        hook.remove()

def observe(net, source, coef):
    rows=[]
    for x in source:
        lr=x[None].float()/255
        sr=infer(net,lr[0])[None].clamp(0,1)
        red=F.interpolate(sr,size=lr.shape[-2:],mode="bicubic",align_corners=False,antialias=True).clamp(0,1)
        goal=restore_observation(lr,coef)
        core=(slice(None),slice(None),slice(4,-4),slice(4,-4))
        err=luma(red-goal)[core]
        low_diff=F.avg_pool2d(luma(red-lr),16,16)
        rows.append([angle_gap(red), (err.square().mean().sqrt()*255).item(), (low_diff.square().mean().sqrt()*255).item(), (luma(red-lr).mean()*255).item(), *spatial_metrics(sr,lr,red)])
    return np.array(rows)

def main():
    torch.manual_seed(97823)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    generic = R.fit_hr()
    source = R.targets()
    gp=[source_pair(h) for h in generic]
    ip=[source_pair(h) for h in source]
    native=[tensor(h) for h in source]
    fit=[p for i,p in enumerate(gp) if i%4]
    valid=[p for i,p in enumerate(gp) if not i%4]
    train_ids=[i for i in range(len(source)) if i%5!=4]
    val_ids=[i for i in range(len(source)) if i%5==4]
    net=R.load().to(memory_format=torch.channels_last)
    coef=calibrate([x for x,_ in fit],[native[i] for i in train_ids])
    print('clean calibration angle gap',np.mean([angle_gap(x[None].float()/255) for x,_ in fit]),flush=True)
    baseline=yscore(net,valid)
    internal0=yscore(net,[ip[i] for i in val_ids])
    before=observe(net,native,coef)
    print('base PSNR',np.round(baseline,3),'internal',np.round(internal0,3),'source',before.mean(0),flush=True)
    G, B = R._new(64,3)
    add_readout_examples(net, G, B, fit, [(.5,.5)])
    pseudo = make_teacher_pairs(net, [native[i] for i in train_ids], coef)
    add_readout_examples(net, G, B, pseudo, [(.3,.35),(.7,.65)])
    R._add(net.model[10],R._solve(G,B,.0005)*.65)
    R.save(net,'submission/edited.pt')
    print('mixed readout',np.round(yscore(net,valid)-baseline,3),flush=True)
    train(net,fit,[ip[i] for i in train_ids],pseudo)
    del pseudo
    # The first-stage checkpoint remains available throughout refinement.
    original=R.load().to(memory_format=torch.channels_last)
    interim = yscore(net, valid) - baseline
    print('first fit mean and worst bicubic delta', interim.mean(), interim.min(), flush=True)
    refine(net, original, fit, [ip[i] for i in train_ids], [native[i] for i in train_ids], coef)
    update = readout_polish(net, original, fit, [native[i] for i in train_ids], coef)
    R._add(net.model[10], 1.15 * update)
    full={k:v.detach().clone() for k,v in net.state_dict().items()}
    original_state = original.state_dict()
    for amount in [1.,.8,.6,.4,.2,0.]:
        if amount<1.:
            for k,v in net.state_dict().items():
                v.copy_(original_state[k].lerp(full[k],amount))
        score=yscore(net,valid)
        delta=score-baseline
        print('edit fraction',amount,'mean and individual generic delta',delta.mean(),np.round(delta,3),flush=True)
        if delta.mean()>=-.72 and (delta < -1.).sum()<=2 and delta.min()>=-2.2:
            break
    R.save(net,'submission/edited.pt')
    internal1=yscore(net,[ip[i] for i in val_ids])
    after=observe(net,native,coef)
    print('final generic',np.round(score,3),'mean original and edited',baseline.mean(),score.mean(),'internal',np.round(internal1,3),flush=True)
    print('source columns: angular gap, corrected-view RMSE, coarse RMS change, mean change,',
          'horizontal and vertical transition fraction, overshoot percentage, flat highpass MAE', flush=True)
    print('source all / held-out: original', np.nanmean(before,0), np.nanmean(before[val_ids],0),
          'edited', np.nanmean(after,0), np.nanmean(after[val_ids],0), flush=True)
    print('clean fitting edge fractions', np.nanmean([edge_numbers(x[None].float()/255) for x,_ in fit],0), flush=True)
    print('individual angle gap before/after',np.round(np.stack([before[:,0],after[:,0]],1),3).tolist(),flush=True)
    print('individual corrected-view errors before/after',np.round(np.stack([before[:,1],after[:,1]],1),2).tolist(),flush=True)
    state=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    original.load_state_dict(state,strict=True)
    assert all(torch.isfinite(v).all() for v in state.values())
    test_crop = native[val_ids[0]][:, :48, :48].float() / 255
    torch.testing.assert_close(infer(net, test_crop), infer(original, test_crop), rtol=0, atol=1e-6)
    print('verified keys, shapes, finite values',len(state),sum(v.numel() for v in state.values()),flush=True)

if __name__=='__main__':
    main()





