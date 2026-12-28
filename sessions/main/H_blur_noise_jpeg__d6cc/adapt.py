"""Run on the case GPU. The public checkpoint always contains just the original network."""
import os
from pathlib import Path
import shutil
import copy
import time
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

# Steps, peak learning rate, LR crop side, batch size, ordinary examples per batch.
PHASES = [(1400, 1.5e-4, 40, 12, 3), (2000, 1.0e-4, 48, 12, 3),
          (1800, 6.0e-5, 56, 12, 3), (1600, 4.5e-5, 64, 12, 2)]
OUTPUT = 'submission/edited.pt'


def make_data(images, rng, versions):
    data = []
    for h in images:
        for version in range(versions):
            a = h
            if version:
                y, x = rng.randint(0, 32, size=2)
                a = a[y:, x:]
                if version >= 2 and rng.rand()<.6:
                    # Vary the clean scene's illumination, before producing either input domain.
                    gamma = rng.uniform(.82,1.22)
                    gain = rng.uniform(.90,1.08)
                    lut = np.clip(np.rint(255*gain*(np.arange(256)/255)**gamma),0,255).astype(np.uint8)
                    a = cv2.LUT(a,lut)
                if version % 3 == 2:
                    a = cv2.resize(a, None, fx=.75, fy=.75, interpolation=cv2.INTER_AREA)
            a = np.ascontiguousarray(a[:a.shape[0]//8*8, :a.shape[1]//8*8])
            data.append(tuple(torch.from_numpy(im).cuda().permute(2,0,1)
                              for im in (a, degrade(a), R.bicubic(a))))
    return data


def patches(data, rng, p, batch, n_plain, scene_weights=None):
    xs, ys, weights = [], [], []
    for j in range(batch):
        index = rng.randint(len(data))
        h, m, b = data[index]
        if scene_weights is not None:
            weights.append(scene_weights[index//4, int(j<n_plain)])
        l = b if j < n_plain else m
        y, x = rng.randint(l.shape[1]-p+1), rng.randint(l.shape[2]-p+1)
        a = l[:, y:y+p, x:x+p]
        t = h[:, 4*y:4*(y+p), 4*x:4*(x+p)]
        flip = tuple(i for i in (1,2) if rng.randint(2))
        xs.append(a.flip(flip))
        ys.append(t.flip(flip))
    norm = lambda seq: torch.stack(seq).to(memory_format=torch.channels_last).float().div_(255)
    return norm(xs), norm(ys), torch.as_tensor(weights,dtype=torch.float32,device='cuda')


def evaluation(net, data, dense=False):
    positions = [(y,x) for y in (.12,.50,.88) for x in (.12,.50,.88)] if dense else [(.18,.19),(.5,.75),(.82,.34)]
    result = []
    for h, m, b in data:
        scores = []
        for l in [m, b]:
            ds = []
            for fy,fx in positions:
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
    data = make_data(imgs[:38], rng, 2 if phase==0 else 4)
    validation = make_data(imgs[38:45],rng,1)
    train_images = imgs[:38] if phase==3 else None
    del imgs
    net = R.load().to(memory_format=torch.channels_last)
    teacher = R.load().to(memory_format=torch.channels_last)
    if phase:
        net.load_state_dict(torch.load('work/stage_start.pt',map_location='cpu',weights_only=True))
    average = copy.deepcopy(net)
    current_params = list(net.parameters())
    average_params = list(average.parameters())
    dense = phase==3
    baseline = evaluation(teacher, validation, dense=dense)
    scene_weights = None
    if phase==3:
        prior_scores = evaluation(net,data[::4])
        error_levels = 10**(-prior_scores/10)
        scene_weights = np.clip(np.median(error_levels,axis=0) / error_levels,.45,2.25)
    print('base [model, bicubic]',np.round(baseline,3).tolist(),flush=True)
    best = -1e6 if phase==0 else evaluation(net,validation,dense=dense)[:,0].mean()
    for param in net.parameters():
        param.requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=lr, fused=True)
    scaler = torch.amp.GradScaler('cuda',init_scale=1024)
    yw = torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    start = time.monotonic()
    for i in range(1,steps+1):
        rate=lr*(.12+.88*.5*(1+np.cos(np.pi*(i-1)/steps)))
        opt.param_groups[0]['lr'] = rate
        if phase==3 and i in (401,801,1201):
            del data
            data=make_data(train_images,rng,4)
        x, hr, weights = patches(data,rng,patch,batch,plain,scene_weights)
        with torch.autocast('cuda',torch.float16):
            anchor = teacher(x[:plain]).float()
        with torch.enable_grad(), torch.autocast('cuda',torch.float16):
            sr = net(x).float()
            # Ignore crop boundaries where supervised HR has context unavailable to SR.
            err = (sr-hr)[:,:,8:-8,8:-8]
            yerr = (err*yw).sum(1)
            rms = (yerr.square().mean((1,2))+.000009).sqrt()
            loss = .48*err.abs().mean()+.52*rms.mean()
            if phase==3:
                # Fixed per-scene weights approximate the local slope of mean image PSNR.
                energy=(weights*yerr.square().mean((1,2))).mean()
                loss=.32*err.abs().mean()+.18*rms.mean()+.50*energy/.055
            anchor_weight=.08 if phase==3 else .18
            loss = loss + anchor_weight*(sr[:plain]-anchor).abs().mean()
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
        scaler.step(opt)
        scaler.update()
        if i % 8 == 0:
            # Approximately 80 steps of smoothing after a short warmup.
            torch._foreach_lerp_(average_params, current_params, max(.09, 8/i))
        if i==80 and phase==0:
            write(average)
        if i%200==0 or i==steps:
            d = evaluation(average,validation,dense=dense)
            changes = d-baseline
            print('phase/step',phase,i,'PSNR',d.mean(0).round(3),'delta',changes.mean(0).round(3),
                  'ordinary by image',changes[:,1].round(3),'seconds',round(time.monotonic()-start),flush=True)
            if changes[:,1].mean()>=-.65 and d[:,0].mean()>best:
                write(average)
                best=d[:,0].mean()
    return best


def refine_readout():
    """Fit a ridge correction to the existing RGB output convolution on training scenes."""
    rng = np.random.RandomState(716)
    data = R.fit_hr()
    train = make_data(data[:38], rng, 2)
    val = make_data(data[38:45], rng, 1)
    net = R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(OUTPUT,map_location='cpu',weights_only=True))
    original = R.load().to(memory_format=torch.channels_last)
    old = evaluation(net,val,dense=True)
    reference = evaluation(original,val,dense=True)
    last = net.model[10]
    saved = copy.deepcopy(last.state_dict())
    activations = []
    hook = last.register_forward_pre_hook(lambda module,args: activations.append(args[0]))
    G,B = R._new(last.in_channels,last.out_channels)
    yw = torch.tensor([.299,.587,.114],device='cuda')[:,None,None]
    # Sample every third HR pixel inside independent training crops and give easy
    # scenes more weight, as mean per-image PSNR does. Limit leverage in flat crops.
    torch.backends.cuda.matmul.allow_tf32 = False
    for h,m,b in train:
        for is_plain,l in [(False,m),(True,b)]:
            gram = torch.zeros_like(G)
            rhs = torch.zeros_like(B)
            error_energy = 0.
            for j in range(4):
                p=64
                y,x=rng.randint(l.shape[1]-p+1),rng.randint(l.shape[2]-p+1)
                lr=l[None,:,y:y+p,x:x+p].float().contiguous(memory_format=torch.channels_last)/255
                hr=h[:,4*y:4*(y+p),4*x:4*(x+p)].float()/255
                sr=net(lr)[0]
                error_energy+=float((((sr-hr)*yw).sum(0)[16:-16,16:-16]).square().mean())/4
                target=.5*(hr+original(lr)[0]) if is_plain else hr
                g=14+j%3
                z=activations.pop()
                cols=F.unfold(z[:,:,g:-g,g:-g],3,stride=3)[0].T
                cols=torch.cat([cols,torch.ones_like(cols[:,:1])],1)
                d=(target-sr)[:,g+1:-g-1:3,g+1:-g-1:3].reshape(3,-1).T
                gram+=(cols.T@cols).double()
                rhs+=(cols.T@d).double()
            weight=(.30 if is_plain else .70)/np.clip(error_energy,.00025,.012)
            G.add_(gram,alpha=weight)
            B.add_(rhs,alpha=weight)
    hook.remove()
    update=R._solve(G,B,2e-4)
    torch.backends.cuda.matmul.allow_tf32 = True
    best=old[:,0].mean()+.005
    for gain in [.5,1.0]:
        last.load_state_dict(saved)
        R._add(last,update*gain)
        scores=evaluation(net,val,dense=True)
        print('readout gain',gain,'mean changes vs trained',(scores-old).mean(0).round(4),flush=True)
        if (scores[:,0].mean()>best and (scores-reference)[:,1].mean()>=-.65
                and (scores-old)[:,1].mean()>=-.12):
            best=scores[:,0].mean()
            write(net)


def next_stage():
    # Each invocation finishes one bounded stage. On interruption repeat that stage.
    marker = Path('work/adaptation_stage.txt')
    phase = int(marker.read_text()) if marker.exists() else 0
    if phase >= len(PHASES):
        print('All training stages complete.')
        return
    run(phase)
    if phase+1==len(PHASES):
        refine_readout()
        selected = R.load()
        selected.load_state_dict(torch.load(OUTPUT,map_location='cpu',weights_only=True),strict=True)
        R.save(selected, "submission/edited.pt")
    shutil.copyfile(OUTPUT,'work/stage_start.new')
    os.replace('work/stage_start.new','work/stage_start.pt')
    marker.write_text(str(phase+1))
    print('Completed stage',phase+1,'of',len(PHASES),flush=True)


if __name__=='__main__':
    next_stage()

