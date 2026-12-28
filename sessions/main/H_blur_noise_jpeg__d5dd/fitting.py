import cv2
import numpy as np
import torch
import torch.nn.functional as F

def degrade(hr):
    x = torch.from_numpy(np.ascontiguousarray(hr)).permute(2,0,1)[None].float()
    x = x.to('cuda' if torch.cuda.is_available() else 'cpu')
    x = F.interpolate(x, scale_factor=.25, mode='bicubic', align_corners=False, antialias=True)
    rgb = x[0].round().clamp(0,255).byte().permute(1,2,0).cpu().numpy()
    ok, data = cv2.imencode('.jpg', rgb[:,:,::-1], [cv2.IMWRITE_JPEG_QUALITY, 61])
    if not ok:
        raise ValueError('JPEG encoding failed')
    return np.ascontiguousarray(cv2.imdecode(data, cv2.IMREAD_COLOR)[:,:,::-1])



"""Train or resume the source adaptation, using the GPU case working directory."""
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R


def u8(a):
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).cuda()

def infer(net, x):
    with torch.autocast('cuda', dtype=torch.float16):
        return net(x.contiguous(memory_format=torch.channels_last)).float()

def patches(x, y, rng, size):
    i = rng.randint(x.shape[1] - size + 1)
    j = rng.randint(x.shape[2] - size + 1)
    return x[:, i:i+size, j:j+size], y[:, 4*i:4*(i+size), 4*j:4*(j+size)]

def augment(x, y, rng):
    if rng.rand() < .5:
        x, y = x.flip([1]), y.flip([1])
    if rng.rand() < .5:
        x, y = x.flip([2]), y.flip([2])
    if rng.rand() < .5:
        x, y = x.transpose(1, 2), y.transpose(1, 2)
    return x, y

def validate(net, items):
    scores = []
    for xs, ys in items:
        sr = infer(net, xs.float()/255)
        scores.append(np.mean([R.psnr_y(a, b.float()/255, border=24) for a,b in zip(sr,ys)]))
    return np.array(scores).reshape(-1,2)

def prepare():
    hrs = R.fit_hr()
    train = []
    valid = []
    rng = np.random.RandomState(394)
    for i, h in enumerate(hrs):
        h = np.ascontiguousarray(h[:h.shape[0]//8*8, :h.shape[1]//8*8])
        y = u8(h)
        source, clean = u8(degrade(h)), u8(R.bicubic(h))
        if i < 38:
            train.append((y, source, clean))
            continue
        # Reuse identical locations between domains.
        state = rng.get_state()
        for x in (source, clean):
            rng.set_state(state)
            pairs = [patches(x,y,rng,min(96, *x.shape[1:])) for _ in range(5)]
            valid.append(tuple(torch.stack(v) for v in zip(*pairs)))
    return train, valid



def train(steps=700, lr=8e-5, seed=721, start=None, clean_count=3):
    torch.backends.cudnn.allow_tf32 = True
    rng = np.random.RandomState(seed)
    net = R.load().to(memory_format=torch.channels_last)
    teacher = R.load().to(memory_format=torch.channels_last)
    if start:
        net.load_state_dict(torch.load(start, map_location='cpu', weights_only=True))
    data, held = prepare()
    original = validate(teacher, held)
    best = -1e6
    if start:
        prev = (validate(net, held) - original).mean(0)
        best = prev[0] if prev[1] > -.72 else -1e6
    print('baseline source/clean',original.mean(0),flush=True)
    net.requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=lr, fused=True)
    t0 = time.monotonic()
    for k in range(1,steps+1):
        xs, ys = [], []
        for j in range(10):
            y, source, clean = data[rng.randint(len(data))]
            x, h = patches(clean if j < clean_count else source, y, rng, 40)
            x, h = augment(x,h,rng)
            xs.append(x)
            ys.append(h)
        x = torch.stack(xs).float()/255
        h = torch.stack(ys).float()/255
        reference = infer(teacher,x[:clean_count])
        opt.param_groups[0]['lr'] = lr*(.10+.90*(1+np.cos(np.pi*(k-1)/steps))/2)
        with torch.enable_grad():
            pred = infer(net,x)
            err = (pred-h)[:,:,12:-12,12:-12]
            # Scale by patch difficulty so that detailed scenes do not dominate a dB objective.
            norm = err.detach().square().mean((1,2,3),keepdim=True).sqrt().clamp(.018,.16)
            lum = (err*err.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
            recon = ((err.abs()+.65*lum.square()/norm)/norm.sqrt()).mean()
            imitation = (pred[:clean_count]-reference)[:,:,12:-12,12:-12].abs().mean()
            loss = recon + 1.5*imitation
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            (loss*64).backward()
        for p in net.parameters():
            if p.grad is not None:
                p.grad.div_(64)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if k in (40,150) or k % 300 == 0 or k == steps:
            score = validate(net,held)
            delta = score-original
            mean = delta.mean(0)
            print('step',k,'s',round(time.monotonic()-t0), 'delta',mean,'clean individual',np.round(delta[:,1],2),'src individual',np.round(delta[:,0],2),flush=True)
            if mean[1] >= -.72 and mean[0] > best:
                R.save(net,'submission/edited.pt')
                best=mean[0]
                print('saved',k,flush=True)
    return original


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


import resolve as R
import numpy as np, torch
import torch.nn.functional as F

def analyze(imgs):
    stats=[]
    for a in imgs:
        x=R.to_t(a)[None]*255
        y=(x*x.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
        dx=x[:,:,:,1:]-x[:,:,:,:-1]
        dy=x[:,:,1:]-x[:,:,:-1]
        # Estimate a per-channel noise floor from the smoothest 8x8 tiles.
        hh=(dx[:,:,1:]-dx[:,:,:-1])*.5
        noise=F.avg_pool2d(hh.square(),8,8).sqrt().flatten(2)
        q=torch.quantile(noise,x.new_tensor([.05,.2,.5]),dim=2)
        # Normalised Fourier anisotropy and colour ratios by orientation.
        details=[]
        for u in (y,x[:,0:1]-x[:,1:2],x[:,2:3]-x[:,1:2]):
            h,w=u.shape[-2:]
            win=torch.hann_window(h,device='cuda')[:,None]*torch.hann_window(w,device='cuda')
            p=torch.fft.fft2(win*(u-u.mean())).abs().square()[0,0]
            fx=torch.fft.fftfreq(w,device='cuda')[None,:]
            fy=torch.fft.fftfreq(h,device='cuda')[:,None]
            for axis,across in ((fx,fy),(fy,fx)):
                along=[]
                for l in (.05,.15,.25,.35,.45):
                    mask=(axis.abs()>=l-.03)&(axis.abs()<l+.03)&(across.abs()<.06)
                    along.append(float(p[mask].mean().log10()))
                details.extend((np.array(along)-along[0])[1:])
        stats.append(np.r_[q.cpu().numpy().flatten(),details])
    print('HH noise q and axis bands',np.round(np.mean(stats,0),3).tolist(),flush=True)


def floor_measure(a):
    x=R.to_t(a)
    y=(x*x.new_tensor([.299,.587,.114])[:,None,None]).sum(0)*255
    b=y.unfold(0,8,8).unfold(1,8,8)
    n=torch.arange(8,device='cuda')
    d=((2*n[None,:]+1)*n[:,None]*np.pi/16).cos()*.5
    d[0]*=2**-.5
    v=(d@(b-128)@d.T)
    dc=v[:,:,0,0]/8+128
    variation=F.max_pool2d(dc[None,None],3,1,1)[0,0]+F.max_pool2d(-dc[None,None],3,1,1)[0,0]
    mask=(dc>12)&(dc<240)
    threshold=torch.quantile(variation[mask],.12)
    take=(variation<=threshold)&mask
    # Higher ACs condition minimally on smooth gradients or DC.
    freq=[(0,2),(2,0),(1,1),(2,1),(1,2),(2,2),(3,1),(1,3),(0,3),(3,0)]
    steps=[8,11,9,10,11,12,13,15,12,11]
    p=[float((v[:,:,i,j][take].abs()>step*.6).float().mean()) for (i,j),step in zip(freq,steps)]
    return np.r_[float(threshold),p]

def floors(group):
    e=np.stack([floor_measure(a) for a in group])
    print('smooth DC range and nonzero ACs',np.round(np.median(e,axis=0),3).tolist(),'individual AC11',np.round(e[:,3],2).tolist(),flush=True)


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


def inspect():
    T=R.targets()
    H=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for h in R.fit_hr(26)]
    print('TARGET',flush=True)
    measure(T)
    floors(T)
    analyze(T)
    B=[R.bicubic(h) for h in H]
    for label,noise,sigmax,sigmay in [('jpeg',0,0,0),('noise3',3,0,0),('noise6',6,0,0),('blurY',0,0,.55),('blurXY',0,.42,.42)]:
        V=[]
        for i,b in enumerate(B):
            x=R.to_t(b)[None]*255
            for dim,s in [(3,sigmax),(2,sigmay)]:
                if s>0:
                    q=torch.arange(-3,4,device='cuda').float()
                    q=(-.5*(q/s).square()).softmax(0)
                    v=q.reshape(1,1,1,7) if dim==3 else q.reshape(1,1,7,1)
                    pad=(3,3,0,0) if dim==3 else (0,0,3,3)
                    x=F.conv2d(F.pad(x,pad,mode='reflect'),v.expand(3,1,*v.shape[2:]),groups=3)
            if noise:
                gen=torch.Generator(device='cuda').manual_seed(i)
                x=x+noise*torch.randn((1,1,*x.shape[-2:]),device='cuda',generator=gen)
            b=R.to_img(x[0]/255)
            _,enc=cv2.imencode('.jpg',b[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,61])
            V.append(np.ascontiguousarray(cv2.imdecode(enc,cv2.IMREAD_COLOR)[:,:,::-1]))
        print(label,flush=True)
        measure(V)
        floors(V)
        if label=='jpeg':
            analyze(V)

inspect()
train(steps=1200)
testnet=R.load().to(memory_format=torch.channels_last)
realcheck(testnet, 'original')
testnet.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
realcheck(testnet, 'jpeg pilot')
