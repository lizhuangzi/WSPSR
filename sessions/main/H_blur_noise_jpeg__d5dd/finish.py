"""Approximate the source optics, sampling, noise and final JPEG coding."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr, *, vertical_side=0.110, horizontal_side=0.010, rgb_sigma=7.0):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1)[None].float()
    x = F.interpolate(x, scale_factor=0.25, mode='bicubic', align_corners=False, antialias=True)

    # Residual blur relative to the antialiased x4 kernel, in LR coordinates.
    for axis, side in ((2, vertical_side), (3, horizontal_side)):
        coeff = x.new_tensor([side, 1 - 2 * side, side])
        if axis == 2:
            kernel, padding = coeff.view(1, 1, 3, 1), (0, 0, 1, 1)
        else:
            kernel, padding = coeff.view(1, 1, 1, 3), (1, 1, 0, 0)
        x = F.conv2d(F.pad(x, padding, mode='replicate'), kernel.expand(3, 1, *kernel.shape[2:]), groups=3)

    # Seed the same CPU RNG on either device, with a distinct stream for each source view.
    seed = (int(hr.shape[0]) * 65537 + int(hr.shape[1]) * 257 + int(hr[0, 0, 0])) % (2**32)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(tuple(x.shape), dtype=np.float32)
    x = x + rgb_sigma * torch.from_numpy(noise).to(device)
    rgb = x[0].round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
    ok, encoded = cv2.imencode('.jpg', rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 61])
    if not ok:
        raise ValueError('JPEG encoding failed')
    return np.ascontiguousarray(cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1])



"""Run inside the GPU case folder with degrade.py available for import."""
import shutil
import math
import os
import time
import numpy as np
import torch
import resolve as R



def to_byte_tensor(image):
    return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).cuda()


def forward(net, x):
    with torch.autocast('cuda', dtype=torch.float16):
        return net(x.contiguous(memory_format=torch.channels_last)).float()


def crop_pair(lr, hr, rng, side):
    row = rng.randint(lr.shape[1] - side + 1)
    col = rng.randint(lr.shape[2] - side + 1)
    return (lr[:, row:row + side, col:col + side],
            hr[:, 4*row:4*(row + side), 4*col:4*(col + side)])


def make_pairs(final_stage):
    train, validation = [], []
    crop_rng = np.random.RandomState(394)
    view_rng = np.random.RandomState(1087 if final_stage else 257)
    for index, original in enumerate(R.fit_hr()):
        variants = [original]
        if index < 38:
            for transpose in (True, False):
                row, col = view_rng.randint(0, 32, size=2)
                view = original[row:, col:]
                if transpose:
                    view = view.transpose(1, 0, 2)
                variants.append(view)
        for view in variants:
            h = np.ascontiguousarray(view[:view.shape[0]//8*8, :view.shape[1]//8*8])
            hr = to_byte_tensor(h)
            if final_stage:
                simulated = degrade(h)
            else:
                simulated = degrade(h, vertical_side=.126, horizontal_side=.018, rgb_sigma=6.2)
            source = to_byte_tensor(simulated)
            clean = to_byte_tensor(R.bicubic(h))
            if index < 38:
                train.append((hr, source, clean))
            else:
                state = crop_rng.get_state()
                for x in (source, clean):
                    crop_rng.set_state(state)
                    tiles = [crop_pair(x, hr, crop_rng, min(96, *x.shape[1:])) for _ in range(5)]
                    validation.append(tuple(torch.stack(v) for v in zip(*tiles)))
    return train, validation


def validate(net, samples):
    scores = []
    for x, h in samples:
        prediction = forward(net, x.float()/255)
        scores.append(np.mean([R.psnr_y(a, b.float()/255, border=24) for a, b in zip(prediction, h)]))
    return np.array(scores).reshape(-1, 2)


def train(final_stage=False):
    # Split the two stages across jobs to stay below the per-job time limit.
    steps = 4400 if final_stage else 4000
    side = 56 if final_stage else 48
    rate_max = 5e-5 if final_stage else 1e-4
    stage_one = 'work/first_stage.pt'
    os.makedirs('submission', exist_ok=True)
    torch.backends.cudnn.allow_tf32 = True
    net = R.load().to(memory_format=torch.channels_last)
    teacher = R.load().to(memory_format=torch.channels_last)
    average = R.load().to(memory_format=torch.channels_last)
    if final_stage:
        state = torch.load(stage_one, map_location='cpu', weights_only=True)
        net.load_state_dict(state)
        average.load_state_dict(state)
        del state
    data, held = make_pairs(final_stage)
    baseline = validate(teacher, held)
    print('baseline source, clean', baseline.mean(0), flush=True)

    weights = list(net.parameters())
    smooth_weights = list(average.parameters())
    net.requires_grad_(True)
    opt = torch.optim.Adam(weights, lr=rate_max, fused=True)
    rng = np.random.RandomState(1399 if final_stage else 721)
    best_gain = -np.inf
    if final_stage:
        incoming = (validate(average, held) - baseline).mean(0)
        print('incoming gains', incoming, flush=True)
        if incoming[1] > -.58:
            best_gain = incoming[0]
            R.save(average, 'submission/edited.pt')
    normal_clean_count = 2 if final_stage else 3
    clean_loss_threshold = -.42 if final_stage else -.48
    clean_count = normal_clean_count
    t0 = time.monotonic()
    for step in range(1, steps + 1):
        xs, ys = [], []
        for j in range(10):
            hr, source, clean = data[rng.randint(len(data))]
            x, y = crop_pair(clean if j < clean_count else source, hr, rng, side)
            for axis in (1, 2):
                if rng.rand() < .5:
                    x, y = x.flip([axis]), y.flip([axis])
            xs.append(x)
            ys.append(y)
        x = torch.stack(xs).float()/255
        y = torch.stack(ys).float()/255
        reference = forward(teacher, x[:clean_count])
        rate = .12 + .88*(1 + math.cos(math.pi*(step-1)/steps))/2
        opt.param_groups[0]['lr'] = rate_max * rate
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            pred = forward(net, x)
            err = (pred-y)[:, :, 16:-16, 16:-16]
            difficulty = err.detach().square().mean((1, 2, 3), keepdim=True).sqrt().clamp(.018, .16)
            lum = (err*err.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
            fit = ((err.abs() + .65*lum.square()/difficulty)/difficulty.sqrt()).mean()
            anchor = (pred[:clean_count]-reference)[:, :, 16:-16, 16:-16].abs().mean()
            ((fit + 1.5*anchor)*64).backward()
        torch._foreach_mul_([p.grad for p in weights if p.grad is not None], 1/64)
        torch.nn.utils.clip_grad_norm_(weights, 1.)
        opt.step()
        torch._foreach_lerp_(smooth_weights, weights, 1/min(step, 100))
        if step in (50, 200) or step % 400 == 0 or step == steps:
            delta = validate(average, held) - baseline
            source_gain, clean_gain = delta.mean(0)
            print('step', step, 'seconds', round(time.monotonic()-t0), 'gains', delta.mean(0),
                  'individual clean', np.round(delta[:, 1], 2), flush=True)
            if clean_gain > -.58 and source_gain > best_gain:
                R.save(average, 'submission/edited.pt')
                best_gain = source_gain
                print('saved', step, flush=True)
            clean_count = normal_clean_count + int(clean_gain < clean_loss_threshold)
    if not np.isfinite(best_gain):
        raise RuntimeError('No checkpoint met the clean validation criterion')


    if not final_stage:
        shutil.copyfile('submission/edited.pt', stage_one)



def realcheck(net, label):
    import cv2
    rows=[]
    for a in R.targets():
        h,w=a.shape[:2]
        i,j=(h-160)//16*8,(w-160)//16*8
        tile=np.ascontiguousarray(a[i:i+160,j:j+160])
        x=R.to_t(tile)
        prediction=net(x[None].contiguous(memory_format=torch.channels_last))[0].clamp(0,1)
        sr=R.to_img(prediction)
        clean=R.to_t(R.bicubic(sr))
        re=R.to_t(degrade(sr))
        def block_ratio(t):
            y=(t*t.new_tensor([.299,.587,.114])[:,None,None]).sum(0)[8:-8,8:-8]
            dx=(y[:,1:]-y[:,:-1]).abs()
            dy=(y[1:]-y[:-1]).abs()
            return float((dx[:,7::8].mean()+dy[7::8,:].mean())/(dx.mean()+dy.mean()+1e-8))
        error=((re-x)*x.new_tensor([.299,.587,.114])[:,None,None]).sum(0)[8:-8,8:-8]
        rows.append([float(-10*error.square().mean().clamp_min(1e-12).log10()),block_ratio(x),block_ratio(clean),float((clean-x).mean()*255)])
    print('REAL',label,'cycle dB / observed boundary / reconstructed boundary / mean RGB change',np.round(np.mean(rows,0),3),flush=True)


def whole_sr(net, x):
    # 24 LR pixels of context on interior tile sides.
    size, margin=144,24
    c,h,w=x.shape
    out=torch.empty(c,4*h,4*w,device='cuda')
    for i in range(0,h,size):
        top,bottom=max(0,i-margin),min(h,i+size+margin)
        for j in range(0,w,size):
            left,right=max(0,j-margin),min(w,j+size+margin)
            a=x[:,top:bottom,left:right]
            b=net(a[None].contiguous(memory_format=torch.channels_last))[0]
            hh,ww=min(h-i,size)*4,min(w-j,size)*4
            ii,jj=(i-top)*4,(j-left)*4
            out[:,4*i:4*i+hh,4*j:4*j+ww]=b[:,ii:ii+hh,jj:jj+ww]
    return out

def fullcheck(base, edit):
    db=[]
    for h in R.fit_hr()[38:]:
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        y=R.to_t(h)
        row=[]
        for a in (degrade(h),R.bicubic(h)):
            x=R.to_t(a)
            row.extend(R.psnr_y(whole_sr(net,x),y) for net in (base,edit))
        db.append(row)
        print('full',len(db),np.round(row,3),flush=True)
    v=np.array(db)
    print('full means [source base, edit, clean base, edit]',v.mean(0),'clean delta',np.round(v[:,3]-v[:,2],3),flush=True)



def verify():
    base = R.load().to(memory_format=torch.channels_last)
    edited = R.load().to(memory_format=torch.channels_last)
    edited.load_state_dict(torch.load('submission/edited.pt', map_location='cpu', weights_only=True), strict=True)
    print('state parameters', sum(p.numel() for p in edited.parameters()),
          'finite', all(bool(p.isfinite().all()) for p in edited.parameters()), flush=True)
    realcheck(base, 'original')
    realcheck(edited, 'final')
    fullcheck(base, edited)



import resolve as R
import numpy as np, torch
import torch.nn.functional as F

def geometry(a):
    x=R.to_t(a)
    y=(x*x.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
    # Overlapping windows, high/low band ratios at fixed angle then subtract angle average.
    w=96
    grid=y.unfold(0,w,48).unfold(1,w,48).reshape(-1,w,w)
    hann=torch.hann_window(w,device='cuda')
    pp=torch.fft.fft2((grid-grid.mean((1,2),keepdim=True))*hann[:,None]*hann[None,:]).abs().square()
    fy=torch.fft.fftfreq(w,device='cuda')[:,None]
    fx=torch.fft.fftfreq(w,device='cuda')[None,:]
    rad=(fy.square()+fx.square()).sqrt()
    theta=torch.atan2(fy,fx)
    powers=[]
    for ang in np.arange(8)*np.pi/8:
        wedge=(theta-ang).cos().abs() > np.cos(np.pi/16)
        band=[pp[:,wedge&(rad>=lo)&(rad<hi)].mean(1).clamp_min(1e-6) for lo,hi in ((.06,.14),(.16,.24),(.31,.39),(.415,.485))]
        powers.append(torch.stack([(b/band[0]).log10().median() for b in band[1:]]))
    # Axis-aligned isolated sharp edges in a +-5 LR pixel window.
    edge=[]
    for im in (y,y.T.contiguous()):
        strip=im.unfold(0,5,3).unfold(1,14,1)
        avg=strip.mean(-2)
        lo=avg[:,:,:3].mean(-1)
        hi=avg[:,:,-3:].mean(-1)
        contrast=hi-lo
        p=(avg-lo[:,:,None])/contrast[:,:,None]
        good=(contrast.abs()>.16)&((p[:,:,:3].abs().amax(2))<.11)&((p[:,:,-3:]-1).abs().amax(2)<.11)
        v=strip.std(-2).mean(-1)/contrast.abs().clamp_min(.001)
        good &= v<.12
        p=p[good]
        if len(p):
            slope=p[:,1:]-p[:,:-1]
            peak,pos=slope.max(1)
            mask=(pos>=5)&(pos<=7)
            peak=peak[mask]
        else:
            peak=y.new_empty(0)
        edge.extend(torch.quantile(peak,y.new_tensor([.5,.8,.95])).tolist() if len(peak)>3 else [np.nan]*3)
    return torch.stack(powers).cpu().numpy(),np.array(edge)

def measure(group):
    g=[geometry(a) for a in group]
    sp=np.stack([v[0] for v in g])
    ed=np.stack([v[1] for v in g])
    print('spectra',np.round(sp.mean(0),3).tolist(),'edges',np.round(np.nanmean(ed,axis=0),3).tolist(),flush=True)
    return sp,ed


def noise_curve(images):
    # Recover pre-quantization standard deviation from the fraction of ACs outside their zero bin.
    # Choose blocks on independent low-frequency features and exclude clipped colours.
    total=torch.zeros((8,8),device='cuda')
    count=torch.zeros(8,device='cuda')
    freq=[(1,1,9),(1,2,11),(2,1,10),(1,3,15),(3,1,13),(2,2,12),(2,3,19),(3,2,17)]
    for a in images:
        x=R.to_t(a)*255
        y=(x*x.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
        b=y.unfold(0,8,8).unfold(1,8,8)
        n=torch.arange(8,device='cuda')
        d=((2*n[None,:]+1)*n[:,None]*np.pi/16).cos()*.5
        d[0]*=2**-.5
        v=d@(b-128)@d.T
        dc=v[:,:,0,0]/8+128
        rng=F.max_pool2d(dc[None,None],3,1,1)[0,0]+F.max_pool2d(-dc[None,None],3,1,1)[0,0]
        grad=v[:,:,1,0].abs()+v[:,:,0,1].abs()
        ok=(rng<8)&(F.avg_pool2d(grad[None,None],3,1,1)[0,0]<22)
        channel_means=F.avg_pool2d(x,8,8)
        ok &= (channel_means.amin(0)>5)&(channel_means.amax(0)<250)
        for k in range(8):
            mask=ok&(dc>=k*32)&(dc<(k+1)*32)
            count[k]+=mask.sum()
            for j,(r,c,q) in enumerate(freq):
                total[k,j]+=((v[:,:,r,c].abs()>.65*q)&mask).sum()
    p=(total/count[:,None].clamp_min(1)).clamp(.001,.999)
    q=torch.tensor([v[2] for v in freq],device='cuda')
    sig=q*.5/(2**.5*torch.erfinv(1-p))
    print('brightness bins counts',count.int().tolist(),'sigma',np.round(sig.median(1).values.cpu().numpy(),2),'by frequency',np.round(sig.cpu().numpy(),1).tolist(),flush=True)


if __name__ == '__main__':
    shutil.copyfile('submission/edited.pt', 'work/first_stage.pt')
    model_samples = [degrade(h[:h.shape[0]//8*8, :h.shape[1]//8*8]) for h in R.fit_hr(26)]
    noise_curve(model_samples)
    measure(model_samples)
    R.compare(degrade, n=26)
    train(final_stage=True)
    verify()
    for path in ('work/jpeg_only.pt', 'work/first_stage.pt'):
        if os.path.isfile(path):
            os.remove(path)
