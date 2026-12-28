"""Run on the case GPU. The public checkpoint always contains just the original network."""
import os
import time
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import resolve as R
from pilot_model import degrade

PHASES = [(800, 1.0e-4, 36, 12, 4)]
OUTPUT = 'work/pilot.pt'


def make_data(images, rng, versions):
    data = []
    for h in images:
        for version in range(versions):
            a = h
            if version:
                y, x = rng.randint(0, 32, size=2)
                a = a[y:, x:]
                if version % 3 == 2:
                    a = cv2.resize(a, None, fx=.75, fy=.75, interpolation=cv2.INTER_AREA)
            a = np.ascontiguousarray(a[:a.shape[0]//8*8, :a.shape[1]//8*8])
            data.append(tuple(torch.from_numpy(im).cuda().permute(2,0,1)
                              for im in (a, degrade(a), R.bicubic(a))))
    return data


def patches(data, rng, p, batch, n_plain):
    xs, ys = [], []
    for j in range(batch):
        h, m, b = data[rng.randint(len(data))]
        l = b if j < n_plain else m
        y, x = rng.randint(l.shape[1]-p+1), rng.randint(l.shape[2]-p+1)
        a = l[:, y:y+p, x:x+p]
        t = h[:, 4*y:4*(y+p), 4*x:4*(x+p)]
        flip = tuple(i for i in (1,2) if rng.randint(2))
        xs.append(a.flip(flip))
        ys.append(t.flip(flip))
    norm = lambda seq: torch.stack(seq).to(memory_format=torch.channels_last).float().div_(255)
    return norm(xs), norm(ys)


def evaluation(net, data):
    result = []
    for h, m, b in data:
        scores = []
        for l in [m, b]:
            ds = []
            for fy,fx in [(.18,.19),(.5,.75),(.82,.34)]:
                p = min(88,*l.shape[-2:])
                y,x = int(fy*(l.shape[1]-p)),int(fx*(l.shape[2]-p))
                lr = l[None,:,y:y+p,x:x+p].float()/255
                sr = net(lr.contiguous(memory_format=torch.channels_last))[0]
                hr = h[:,4*y:4*(y+p),4*x:4*(x+p)].float()/255
                ds.append(10**(-R.psnr_y(sr,hr,border=20)/10))
            scores.append(-10*np.log10(np.mean(ds)))
        result.append(scores)
    return np.array(result)


def write(net):
    R.save(net, OUTPUT+'.new')
    os.replace(OUTPUT+'.new', OUTPUT)


def run(phase=0):
    steps, lr, patch, batch, plain = PHASES[phase]
    torch.manual_seed(1997+phase)
    rng = np.random.RandomState(3707+phase)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    cv2.setNumThreads(1)
    imgs = R.fit_hr()
    data = make_data(imgs[:38], rng, 2 if phase==0 else 3)
    validation = make_data(imgs[38:45],rng,1)
    del imgs
    net = R.load().to(memory_format=torch.channels_last)
    teacher = R.load().to(memory_format=torch.channels_last)
    if phase:
        net.load_state_dict(torch.load(OUTPUT, map_location='cpu', weights_only=True))
    baseline = evaluation(teacher, validation)
    print('base [model, bicubic]',np.round(baseline,3).tolist(),flush=True)
    best = -1e6 if phase==0 else evaluation(net,validation)[:,0].mean()
    for param in net.parameters():
        param.requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=lr, fused=True)
    scaler = torch.amp.GradScaler('cuda',init_scale=1024)
    yw = torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    start = time.monotonic()
    for i in range(1,steps+1):
        rate=lr*(.12+.88*.5*(1+np.cos(np.pi*(i-1)/steps)))
        opt.param_groups[0]['lr'] = rate
        x, hr = patches(data,rng,patch,batch,plain)
        with torch.autocast('cuda',torch.float16):
            anchor = teacher(x[:plain]).float()
        with torch.enable_grad(), torch.autocast('cuda',torch.float16):
            sr = net(x).float()
            # Ignore crop boundaries where supervised HR has context unavailable to SR.
            err = (sr-hr)[:,:,8:-8,8:-8]
            yerr = (err*yw).sum(1)
            rms = (yerr.square().mean((1,2))+.000009).sqrt()
            loss = .48*err.abs().mean()+.52*rms.mean()
            loss = loss + .18*(sr[:plain]-anchor).abs().mean()
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
        scaler.step(opt)
        scaler.update()
        if i==80 and phase==0:
            write(net)
        if i%200==0 or i==steps:
            d = evaluation(net,validation)
            changes = d-baseline
            print('phase/step',phase,i,'PSNR',d.mean(0).round(3),'delta',changes.mean(0).round(3),
                  'ordinary by image',changes[:,1].round(3),'seconds',round(time.monotonic()-start),flush=True)
            if changes[:,1].mean()>=-.65 and d[:,0].mean()>best:
                write(net)
                best=d[:,0].mean()
    return best


if __name__=='__main__':
    run()

