"""Fit from the original weights with deterministic sampling and select on held-out scenes."""
import math
import sys
from copy import deepcopy
import time
import numpy as np
import torch
import resolve as R
# The case runner uploads both source files into work/.
sys.path.insert(0, 'work')
from degrade import degrade

VALID = (32, 34, 36, 38, 40, 42, 44, 46, 48, 49)
STEPS = 6656

def prep(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to('cuda').permute(2, 0, 1)

def data():
    train, val = [], []
    for i, h in enumerate(R.fit_hr()):
        h = np.ascontiguousarray(h[:h.shape[0]//8*8, :h.shape[1]//8*8])
        if i in VALID:
            val.append((prep(h),prep(degrade(h)),prep(R.bicubic(h))))
            continue
        # Transform the HR first: the signed camera kernel stays fixed in image axes.
        for version in range(8):
            hr=h.transpose(1,0,2) if version&1 else h
            if version&2:
                hr=hr[:,::-1]
            if version&4:
                hr=hr[::-1]
            hr=np.ascontiguousarray(hr)
            if (i+version)%4==0:
                x=R.to_t(hr)[None]
                shape=tuple(max(8,round(s*.78/8)*8) for s in hr.shape[:2])
                hr=R.to_img(torch.nn.functional.interpolate(x,size=shape,mode='bicubic',antialias=True,align_corners=False)[0])
            train.append((prep(hr),prep(degrade(hr)),prep(R.bicubic(hr))))
    return train, val

def evaluate(net, val):
    scores = []
    for hr, src, clean in val:
        height, width = clean.shape[-2:]
        row = []
        for x in (src, clean):
            patch_scores = []
            for fy, fx in ((.31,.36),(.69,.64)):
                p = 96
                y, k = int((height-p)*fy), int((width-p)*fx)
                inp = x[:,y:y+p,k:k+p][None].float()/255
                out = net(inp)[0]
                target = hr[:,4*y:4*(y+p),4*k:4*(k+p)].float()/255
                patch_scores.append(R.psnr_y(out, target, border=16))
            row.append(np.mean(patch_scores))
        scores.append(row)
    return np.array(scores)

def batch(train, rng, batch_size, p, step):
    xs, ys, flags = [], [], []
    for j in range(batch_size):
        hr, src, clean = train[rng.randint(len(train))]
        use_clean = (j+step)%batch_size < batch_size//3
        x = clean if use_clean else src
        y, k = rng.randint(x.shape[1]-p+1), rng.randint(x.shape[2]-p+1)
        inp, target = x[:,y:y+p,k:k+p], hr[:,4*y:4*(y+p),4*k:4*(k+p)]
        xs.append(inp)
        ys.append(target)
        flags.append(use_clean)
    return (torch.stack(xs).float()/255, torch.stack(ys).float()/255,
            torch.tensor(flags,device='cuda'))

def train_model():
    torch.manual_seed(463)
    rng = np.random.RandomState(463)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    train, val = data()
    net = R.load().to(memory_format=torch.channels_last)
    base = evaluate(net,val)
    print("base PSNR [model, bicubic]", np.round(base,3).tolist(), flush=True)
    teacher=deepcopy(net)
    average=deepcopy(net)
    best = -1e6
    for p in net.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4, fused=True)
    scaler = torch.amp.GradScaler('cuda',init_scale=256)
    w = torch.tensor([.299,.587,.114], device='cuda').view(1,3,1,1)
    weights=list(net.parameters())
    averaged=list(average.parameters())
    t0 = time.time()
    for step in range(1,STEPS+1):
        lr = 1e-4*(.08+.92*(1+math.cos(math.pi*(step-1)/STEPS))/2)
        opt.param_groups[0]['lr'] = lr*min(1,step/35)
        x, y, clean = batch(train,rng,12,40,step)
        x = x.contiguous(memory_format=torch.channels_last)
        # Increase clean supervision on patches where the current model regresses.
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.float16):
            reference = teacher(x[clean]).float()
        ref_diff=(reference-y[clean])[:,:,12:-12,12:-12]
        ref_rms=((ref_diff*w).sum(1).square().mean((1,2))+1e-5).sqrt()
        with torch.enable_grad():
            with torch.autocast('cuda', dtype=torch.float16):
                pred = net(x)
            diff = (pred.float()-y)[:,:,12:-12,12:-12]
            lum = (diff*w).sum(1)
            rms = (lum.square().mean((1,2))+1e-5).sqrt()
            rgb = diff.abs().mean((1,2,3))
            loss = ((.75*rms+.25*rgb)/(rms.detach()+.02)).mean()
            loss += .4*((rms[clean]-1.047*ref_rms).relu()/(ref_rms+.02)).mean()
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
        scaler.step(opt)
        scaler.update()
        if step%8==0:
            # Fast early tracking, then an approximately 130-step averaging window.
            rate = max(.06, 1/(step/8))
            torch._foreach_lerp_(averaged, weights, rate)
        if step in (64,256,768,1536,2560,4000,5504,STEPS):
            scores = evaluate(average,val)
            delta = scores-base
            gain, clean = delta.mean(0)
            criterion = gain - 5*max(0,-.4-clean) - max(0,-1.4-np.quantile(delta[:,1],.15))
            print(step,"seconds",round(time.time()-t0,1),"mean gain",np.round(delta.mean(0),3),
                  "bicubic single",delta[:,1].round(3).tolist(),"score",round(criterion,3),flush=True)
            if criterion>best:
                R.save(average,"submission/edited.pt")
                best=criterion
                print("saved",step,flush=True)


def infer(net, x):
    x=R.to_t(x)
    _,h,w=x.shape
    out=torch.empty(3,h*4,w*4,device=x.device)
    for y in range(0,h,128):
        for k in range(0,w,128):
            lo=max(0,y-24); l=max(0,k-24)
            hi=min(y+128,h); r=min(k+128,w)
            t=net(x[None,:,lo:hi+24,l:r+24])[0]
            out[:,y*4:hi*4,k*4:r*4]=t[:,(y-lo)*4:(hi-lo)*4,(k-l)*4:(r-l)*4]
    return out
def reprojection(net,lr):
    h,w=lr.shape[:2]
    p=160;y=(h-p)//2;k=(w-p)//2
    x=lr[y:y+p,k:k+p]
    sr=net(R.to_t(x)[None])[0]
    recon=R.to_t(degrade(R.to_img(sr)))
    delta=(recon-R.to_t(x))[:,5:-5,5:-5]
    yerr=delta[0]*.299+delta[1]*.587+delta[2]*.114
    return float(yerr.square().mean().sqrt()*255),float(yerr.mean()*255)
def diagonal_contrast(a,scale=1):
    v=R.to_t(a)
    v=.299*v[0]+.587*v[1]+.114*v[2]
    n=48*scale
    p=v.unfold(0,n,n//2).unfold(1,n,n//2).reshape(-1,n,n)
    w=torch.hann_window(n,device='cuda'); f=torch.fft.fftfreq(n,device='cuda')*scale
    fx,fy=f[None,:],f[:,None]; radius=(fx.square()+fy.square()).sqrt()
    choose=(radius>.33)&(radius<.47)&(fx.abs()>.16)&(fy.abs()>.16)
    s=torch.fft.fft2((p-p.mean((1,2),keepdim=True))*w*w[:,None]).abs().square()
    plus=s[:,choose&(fx*fy>0)].mean(1)
    minus=s[:,choose&(fx*fy<0)].mean(1)
    return float(torch.log10((plus+1e-6)/(minus+1e-6)).median())

def verify_submission():
    orig=R.load().to(memory_format=torch.channels_last); edited=R.load().to(memory_format=torch.channels_last)
    state=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    edited.load_state_dict(state,strict=True)
    print("Strict load OK, keys",len(state), "all finite",all(torch.isfinite(a).all() for a in state.values()),flush=True)
    records=[]
    directions=[]
    for i,a in enumerate(R.fit_hr()):
        if i not in VALID:continue
        a=a[:a.shape[0]//8*8,:a.shape[1]//8*8]
        gt=R.to_t(a)
        vals=[]
        for x in (degrade(a),R.bicubic(a)):
            vals.extend([R.psnr_y(infer(net,x),gt) for net in (orig,edited)])
        directions.append([diagonal_contrast(degrade(a)),diagonal_contrast(R.bicubic(a)),diagonal_contrast(a,4)])
        records.append(vals)
        print(i, np.round(vals,4),flush=True)
    print("full means source old/new, clean old/new",np.mean(records,0),flush=True)
    scores=np.array([[reprojection(net,a) for net in (orig,edited)] for a in R.targets()])
    print("target reprojection, RMSE and bias: original",scores[:,0].round(3).tolist(),
          "edited",scores[:,1].round(3).tolist(),"means",scores.mean(0).round(3).tolist(),flush=True)
    target_dirs=[]
    for a in R.targets():
        h,w=a.shape[:2];y,k=(h-160)//2,(w-160)//2
        x=a[y:y+160,k:k+160]
        target_dirs.append([diagonal_contrast(a),*[diagonal_contrast(R.to_img(net(R.to_t(x)[None])[0]),4) for net in (orig,edited)]])
    print('diagonal contrast means generic [model,bic,HR]',np.mean(directions,0),
          'target [LR,orig SR,edited SR]',np.mean(target_dirs,0),flush=True)

if __name__ == '__main__':
    train_model()
    verify_submission()

