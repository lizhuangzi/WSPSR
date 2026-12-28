"""Run from the case directory with degrade.py alongside this script."""
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import resolve as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append("work")
from degrade import degrade, _footprint

# Each stage starts from the preceding selected EMA checkpoint.
STAGES = [(4000, 40, 12, 4, 1.4e-4, 713), (3200, 48, 11, 3, 6e-5, 2111), (2800, 64, 10, 3, 4e-5, 5329)]
TRAIN = tuple(range(38)) + (44, 45)
VALID = tuple(range(38, 44))
OUT = "submission/edited.pt"


def byte_tensor(im):
    return torch.from_numpy(np.ascontiguousarray(im)).to("cuda").permute(2, 0, 1)


def dataset(stage_index):
    train, valid = [], []
    for i, im in enumerate(R.fit_hr(46)):
        h, w = im.shape[:2]
        im = np.ascontiguousarray(im[:h//8*8, :w//8*8])
        if i in TRAIN:
            # Geometric transforms precede the optical footprint.
            alt = im[::-1] if (i+stage_index)%2 else im[:,::-1]
            if (i+stage_index)%3:
                alt = alt.transpose(1,0,2)
            if stage_index >= 2:
                # Shift the alternate HR crop before rendering to sample new lattice phases.
                oy,ox = (i+1)%4,(3*i+2)%4
                ah,aw = alt.shape[:2]
                alt = alt[oy:oy+(ah-oy)//8*8,ox:ox+(aw-ox)//8*8]
            for hr in (im, np.ascontiguousarray(alt)):
                train.append(tuple(byte_tensor(a) for a in (hr,R.bicubic(hr),degrade(hr))))
            continue
        if i in VALID:
            b, s = R.bicubic(im), degrade(im)
            h, w = b.shape[:2]
            p = min(h,w,96)
            crops = []
            for u,v in ((.12,.15),(.12,.70),(.50,.33),(.50,.85),(.85,.12),(.85,.71)):
                y,x = int(u*(h-p)),int(v*(w-p))
                crops.append((R.to_t(im[4*y:4*(y+p),4*x:4*(x+p)]),
                              R.to_t(b[y:y+p,x:x+p]),R.to_t(s[y:y+p,x:x+p])))
            valid.append(crops)
    return train, valid


def scores(net, valid):
    rows = []
    for crops in valid:
        hr,b,s = [torch.stack(t) for t in zip(*crops)]
        values = []
        for inp in (b,s):
            pred = net(inp.contiguous(memory_format=torch.channels_last))
            db = np.array([R.psnr_y(x,y) for x,y in zip(pred,hr)])
            values.append(-10*np.log10(np.mean(10**(-db/10))))
        rows.append(values)
    return np.array(rows)


def batch(train, rng, patch, size, ordinary):
    xx, yy = [], []
    for j in range(size):
        hr,b,s = train[rng.randint(len(train))]
        lr = b if j < ordinary else s
        y,x = rng.randint(lr.shape[1]-patch+1),rng.randint(lr.shape[2]-patch+1)
        xx.append(lr[:,y:y+patch,x:x+patch])
        yy.append(hr[:,4*y:4*(y+patch),4*x:4*(x+patch)])
    x,y = torch.stack(xx).float()/255,torch.stack(yy).float()/255
    # Apply a shared affine RGB exposure perturbation within the valid range.
    if rng.rand() < .4:
        slope = float(rng.uniform(.80,1))
        off = torch.tensor(rng.uniform(0,1-slope,(1,3,1,1)),device="cuda",dtype=x.dtype)
        x,y = x*slope+off,y*slope+off
    return x.contiguous(memory_format=torch.channels_last),y


def source_batch(images, rng, patch):
    crops = []
    for _ in range(2):
        im = images[rng.randint(len(images))]
        y = rng.randint(im.shape[1]-patch+1)
        x = rng.randint(im.shape[2]-patch+1)
        crops.append(im[:,y:y+patch,x:x+patch])
    return torch.stack(crops).float()/255


def observation_loss(sr, lr, kernel):
    # Only interior measurements have complete HR support inside the crop.
    batch, channels, h, w = sr.shape
    rgb = sr.clamp(0,1).reshape(batch*channels,1,h,w)
    projected = F.conv2d(rgb,kernel,padding=9,stride=4)
    diff = projected.reshape_as(lr)[:,:,4:-4,4:-4] - lr[:,:,4:-4,4:-4]
    # Quantization allows a half-code interval around each observed channel.
    return (diff.abs()-.5/255).clamp_min(0).mean()


def run_stage(index, fresh):
    steps,patch,size,ordinary,rate,seed = STAGES[index]
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    torch.backends.cudnn.allow_tf32 = True
    teacher = R.load().to(memory_format=torch.channels_last)
    net = R.load().to(memory_format=torch.channels_last)
    ema = R.load().to(memory_format=torch.channels_last)
    if not fresh:
        state = torch.load(OUT, map_location="cpu", weights_only=True)
        net.load_state_dict(state)
        ema.load_state_dict(state)
        del state
    train,valid = dataset(index)
    real = [byte_tensor(im) for i,im in enumerate(R.targets()) if i%4] if index else []
    kernel = _footprint("cuda")
    base = scores(teacher,valid)
    prev = scores(ema,valid) if not fresh else base
    best = (prev-base)[:,1].mean()
    print("validation originals",base.round(3).tolist(),"starting gains",(prev-base).mean(0),flush=True)
    if fresh:
        R.save(net,OUT)
    for param in net.parameters():
        param.requires_grad_(True)
    ps = list(net.parameters())
    av = list(ema.parameters())
    opt = torch.optim.Adam(ps, lr=rate, fused=True)
    scaler = torch.amp.GradScaler("cuda",init_scale=512)
    w = torch.tensor([.299,.587,.114],device="cuda")[None,:,None,None]
    t0 = time.monotonic()
    for step in range(1,steps+1):
        opt.param_groups[0]["lr"] = rate*(.08+.92*.5*(1+np.cos(np.pi*(step-1)/steps)))
        x,hr = batch(train,rng,patch,size,ordinary)
        with torch.autocast("cuda",dtype=torch.float16):
            ref = teacher(x[:ordinary]).float().clamp_(0,1)
        hr[:ordinary].lerp_(ref,.45)
        if real:
            observed = source_batch(real,rng,patch)
            x = torch.cat((x,observed)).contiguous(memory_format=torch.channels_last)
        with torch.enable_grad():
            with torch.autocast("cuda",dtype=torch.float16):
                pred = net(x).float()
            err = (pred[:size]-hr)[:,:,4:-4,4:-4]
            ey = (err*w).sum(1)
            loss = (ey.square().mean((1,2))+(1.5/255)**2).sqrt().mean() + .32*err.abs().mean()
            if real:
                loss = loss + .20*observation_loss(pred[size:],observed,kernel)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(ps,1.0)
            scaler.step(opt)
            scaler.update()
        torch._foreach_lerp_(av,ps,1/min(100,step))
        if step%250==0:
            print("stage",index+1,"step",step,"seconds",round(time.monotonic()-t0,1),"loss",round(loss.item(),5),flush=True)
        if step in (100,300,600) or step%1000==0 or step==steps:
            delta = scores(ema,valid)-base
            print("check",step,"mean changes",delta.mean(0).round(3),
                  "bicubic",delta[:,0].round(2),"source",delta[:,1].round(2),flush=True)
            if delta[:,0].mean()>=-.65 and delta[:,1].mean()>best:
                best = delta[:,1].mean()
                R.save(ema, OUT)
                print("saved",step,flush=True)


def calibrate():
    """Fit a small, validation-selected correction to the existing final convolution."""
    torch.manual_seed(1920)
    rng = np.random.RandomState(1920)
    train,valid = dataset(len(STAGES)-1)
    teacher = R.load().to(memory_format=torch.channels_last)
    net = R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(OUT,map_location="cpu",weights_only=True))
    layer = net.model[10]
    base = scores(teacher,valid)
    start = scores(net,valid)
    initial = {k:v.clone() for k,v in layer.state_dict().items()}
    seen = []
    hook = layer.register_forward_pre_hook(lambda mod, inp: seen.append(inp[0]))
    G,B = R._new(layer.in_channels,layer.out_channels)
    ids = torch.arange(8,device="cuda")[:,None]
    weights = torch.tensor([.299,.587,.114],device="cuda")[None,:,None,None]
    for _ in range(180):
        x,hr = batch(train,rng,48,8,3)
        hr[:3].lerp_(teacher(x[:3]).clamp(0,1),.45)
        pred = net(x)
        z = seen.pop()
        err = hr-pred
        ey = (err*weights).sum(1)[:,4:-4,4:-4]
        # Approximate the per-patch RMSE weighting used during training.
        scale = (ey.square().mean((1,2))+.008**2).pow(-.25)
        yy,xx = [torch.randint(4,n-4,(8,1024),device="cuda") for n in hr.shape[-2:]]
        tiles = z.unfold(2,3,1).unfold(3,3,1).permute(0,2,3,1,4,5)
        features = tiles[ids,yy-1,xx-1].reshape(8,1024,-1)
        features = torch.cat([features,torch.ones_like(features[:,:,:1])],-1)
        design = (features*scale[:,None,None]).flatten(0,1)
        target = (err.permute(0,2,3,1)[ids,yy,xx]*scale[:,None,None]).flatten(0,1)
        G += (design.T@design).double()
        B += (design.T@target).double()
    hook.remove()
    best = .012  # Require a measurable dB increment over the incoming checkpoint.
    for ridge in (1.e-4,1.e-6):
        sol = R._solve(G,B,ridge)
        for strength in (.25,.6,1.):
            layer.load_state_dict(initial)
            R._add(layer,sol*strength)
            now = scores(net,valid)
            inc = (now-start).mean(0)
            absolute = (now-base).mean(0)
            print("readout",ridge,strength,"increments",inc.round(4),"vs original",absolute.round(4),flush=True)
            if inc[1]>best and inc[0]>=-.04 and absolute[0]>=-.65:
                R.save(net,OUT)
                best=inc[1]
                print("saved readout",ridge,strength,flush=True)



def main():
    # A completed-stage snapshot is committed by rename. Interrupted stages can be retried.
    snapshots = [Path(f"work/adapt_after_{i}.pt") for i in range(1,len(STAGES))]
    index = max((i for i,p in enumerate(snapshots,1) if p.exists()),default=0)
    if index:
        shutil.copyfile(snapshots[index-1],OUT)
    run_stage(index,fresh=index==0)
    if index+1 < len(STAGES):
        dest = snapshots[index]
        temp = dest.with_suffix(".tmp")
        shutil.copyfile(OUT,temp)
        temp.replace(dest)
        print("Completed stage",index+1,"Run adapt.py again for the next stage.",flush=True)
        for old in snapshots[:index]:
            old.unlink(missing_ok=True)
    else:
        calibrate()
        for old in snapshots:
            old.unlink(missing_ok=True)
        print("Adaptation complete.",flush=True)


if __name__=="__main__":
    main()
