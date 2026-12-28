"""Adapt an RRDB network using source-model pairs and bicubic preservation pairs.

Each invocation runs the next stage and records its completion inside work/.
"""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
import resolve as R
from degrade import degrade

torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
torch.set_num_threads(1)
BEST_PATH=Path("submission/edited.pt")
best_gain=-float("inf")
robust_cases=None
robust_base=0.
nominal_floor=-float("inf")

def record(model,cases,base,step):
    global best_gain
    score=evaluate(model,cases)
    delta=score-base
    clean,gain=delta.mean(0)
    print("check",step,"PSNR",score.mean(0).round(3),"delta",delta.mean(0).round(3),
          "bicubic per image",delta[:,0].round(2),"source per image",delta[:,1].round(2),flush=True)
    objective=gain
    if robust_cases is not None:
        mild=mild_score(model,robust_cases)-robust_base
        objective=gain+.24*mild
        print("mild gain",round(mild,3),"selection objective",round(objective,3),flush=True)
    if clean>=-.72 and gain>=nominal_floor and objective>best_gain:
        best_gain=objective
        R.save(model,"submission/edited.pt")
        print("saved",round(gain,4),flush=True)


def valset(hrs):
    cases = []
    for i, h in enumerate(hrs):
        h = h[:h.shape[0]//8*8, :h.shape[1]//8*8]
        clear, source = R.bicubic(h), degrade(h)
        patches = []
        for cy, cx in ((0.28, 0.31), (0.67, 0.70), (0.43,0.56)):
            ph, pw = min(88, clear.shape[0]), min(88, clear.shape[1])
            y = round(cy*(clear.shape[0]-ph))
            x = round(cx*(clear.shape[1]-pw))
            patches.append(tuple(R.to_t(a[s*y:s*(y+ph), s*x:s*(x+pw)]) for a,s in ((h,4),(clear,1),(source,1))))
        cases.append(tuple(torch.stack(a) for a in zip(*patches)))
    return cases

@torch.no_grad()
def evaluate(model, cases):
    results = []
    for h, clear, source in cases:
        row = []
        for inp in (clear, source):
            sr = model(inp)
            db = np.array([R.psnr_y(a,b,border=24) for a,b in zip(sr,h)])
            row.append(-10*np.log10(np.mean(10**(-db/10))))
        results.append(row)
    return np.array(results)


@torch.no_grad()
def real_checks(model):
    rows=[]
    changes=[]
    for img in R.targets():
        x=R.to_t(img)
        h,w=img.shape[:2]
        out=np.empty((4*h,4*w,3),dtype=np.uint8)
        for y in range(0,h,160):
            for c in range(0,w,160):
                b,e=min(y+160,h),min(c+160,w)
                y0,c0=max(0,y-20),max(0,c-20)
                patch=x[:,y0:min(h,b+20),c0:min(w,e+20)]
                sr=model(patch[None])[0]
                out[4*y:4*b,4*c:4*e]=R.to_img(sr[:,4*(y-y0):4*(b-y0),4*(c-c0):4*(e-c0)])
        diff=R.to_t(degrade(out))-x
        dy=(diff*diff.new_tensor([.299,.587,.114])[:,None,None]).sum(0)[6:-6,6:-6]*255
        rows.append([float(dy.square().mean().sqrt()),float(dy.mean())])
        clean=R.to_t(R.bicubic(out))
        def detail(c):
            y=(c*c.new_tensor([.299,.587,.114])[:,None,None]).sum(0,keepdim=True)
            smooth=torch.nn.functional.avg_pool2d(y[None],3,stride=1)[0]
            hp=y[:,1:-1,1:-1]-smooth
            uv=(c-y).square().mean().sqrt()
            return torch.stack([hp.square().mean().sqrt(),uv])
        changes.append((detail(clean)/detail(x).clamp_min(1e-6)).cpu().numpy())
    print("target mean ratios of recovered LR fine-luma RMS and chroma RMS",
          np.mean(changes,axis=0).round(3),flush=True)
    return np.array(rows)


@torch.no_grad()
def full_scores(net,held):
    rows=[]
    weights=torch.tensor([65.481,128.553,24.966],device='cuda').view(3,1,1)
    for a in held:
        a=a[:a.shape[0]//8*8,:a.shape[1]//8*8]
        ht=R.to_t(a)
        scores=[]
        for im in (R.bicubic(a),degrade(a)):
            x=R.to_t(im)
            h,w=im.shape[:2]
            err=torch.zeros((),device='cuda',dtype=torch.float64)
            count=0
            for y in range(0,h,144):
                for c in range(0,w,144):
                    y2,c2=min(y+144,h),min(c+144,w)
                    ya,ca=max(0,y-20),max(0,c-20)
                    patch=x[:,ya:min(h,y2+20),ca:min(w,c2+20)]
                    sr=net(patch[None])[0]
                    r0,r1=max(4*y,4),min(4*y2,4*h-4)
                    s0,s1=max(4*c,4),min(4*c2,4*w-4)
                    if r1<=r0 or s1<=s0: continue
                    sr=sr[:,r0-4*ya:r1-4*ya,s0-4*ca:s1-4*ca]
                    d=(sr.clamp(0,1).mul(255).round().div(255)-ht[:,r0:r1,s0:s1])
                    err+=(d*weights).sum(0).square().sum(dtype=torch.float64)
                    count+=(r1-r0)*(s1-s0)
            scores.append(float(10*torch.log10(255**2*count/err)))
        rows.append(scores)
    return np.array(rows)


def train_bank(hrs, stage):
    bank = []
    rng = np.random.RandomState(901+stage)
    for h in hrs:
        h = h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        # Transform the HR scene before synthesizing LR so the source axes stay fixed.
        for variant in range(2):
            a = h
            if variant:
                if rng.rand() < .5: a = a.transpose(1,0,2)
                if rng.rand() < .5: a = a[::-1]
                if rng.rand() < .5: a = a[:,::-1]
            a = np.ascontiguousarray(a)
            pack = lambda v: torch.as_tensor(np.ascontiguousarray(v),device='cuda').permute(2,0,1)
            if stage and variant:
                # Perturb the clean scene before either of its two observations.
                t=R.to_t(a)
                t=t.pow(float(rng.uniform(.88,1.14)))*float(rng.uniform(.94,1.07))
                a=R.to_img(t)
            clean=R.bicubic(a)
            source=degrade(a)
            if stage and variant:
                # Vary the uncertain contrast loss more than the optical blur.
                c=R.to_t(clean)
                d=R.to_t(source)-c
                smooth=torch.nn.functional.avg_pool2d(
                    torch.nn.functional.pad(d[None],(7,7,7,7),mode='reflect'),15,1)[0]
                low=float(rng.uniform(.65,1.28))
                high=float(rng.uniform(.91,1.09))
                source=R.to_img(c+low*smooth+high*(d-smooth))
                if stage==2 and rng.rand()<.66:
                    import cv2
                    sigma=float(rng.uniform(1.6,2.2))
                    optical=R.to_t(R.bicubic(cv2.GaussianBlur(a,(0,0),sigma,borderType=cv2.BORDER_REFLECT)))
                    lum=(optical*optical.new_tensor([.299,.587,.114])[:,None,None]).sum(0,keepdim=True)
                    optical=lum+float(rng.uniform(.77,.87))*(optical-lum)
                    share_tone=float(rng.uniform(0,.75))
                    source=R.to_img(share_tone*R.to_t(source)+(1-share_tone)*optical)
            bank.append((pack(a),pack(clean),pack(source)))
    return bank

def batch(bank,rng,bs,p,share,realbank=None,softbank=None):
    inp,gt,clean_ref=[],[],[]
    nc=int(round(bs*share))
    for j in range(bs):
        pool=realbank if realbank is not None and j==bs-1 else bank
        if j==0 and softbank is not None:
            pool=softbank
        h,clean,source = pool[rng.randint(len(pool))]
        l=clean if j<nc else source
        y = rng.randint(l.shape[1]-p+1)
        x = rng.randint(l.shape[2]-p+1)
        inp.append(l[:,y:y+p,x:x+p])
        gt.append(h[:,4*y:4*(y+p),4*x:4*(x+p)])
        clean_ref.append(clean[:,y:y+p,x:x+p])
    return (torch.stack(inp).float().div_(255).contiguous(memory_format=torch.channels_last),
            torch.stack(gt).float().div_(255),nc,torch.stack(clean_ref).float().div_(255))


def image_loss(output, truth, border=12):
    diff = (output.float()-truth.float())[:,:,border:-border,border:-border]
    dy = (diff*diff.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1)
    yrms = (dy.square().mean((1,2))+1e-7).sqrt()
    rgb = diff.abs().mean((1,2,3))
    return .35*rgb+.65*yrms, yrms.detach()

def refine(model, teacher, bank, cases, base, *, steps, rate, endrate, bs, psize,
           share, seed, interval, anchor, lr_weight=0., realbank=None, softbank=None):
    rng = np.random.RandomState(seed)
    params = list(model.parameters())
    for p in params:
        p.requires_grad_(True)
    optimizer = torch.optim.Adam(params,lr=rate,fused=True)
    import copy
    ema=copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    averaged=list(ema.parameters())
    scaler = torch.amp.GradScaler('cuda',init_scale=128.)
    start = time.monotonic()
    acc=[]
    t=(torch.arange(16,device='cuda')-7.5).abs()/4
    k=torch.where(t<=1,(1.5*t-2.5)*t*t+1,((-.5*t+2.5)*t-4)*t+2)
    k=k/k.sum()
    analysis_kernel=(k[:,None]*k[None,:]).view(1,1,16,16).expand(3,1,16,16)
    for step in range(1,steps+1):
        current=endrate+(rate-endrate)*(.5+.5*np.cos(np.pi*(step-1)/steps))
        for group in optimizer.param_groups:
            group['lr']=current
        x, y, nc, clean_lr = batch(bank,rng,bs,psize,share,realbank,softbank)
        with torch.autocast('cuda',dtype=torch.float16):
            reference=teacher(x[:nc]).float()
            with torch.enable_grad():
                pred=model(x)
                margin=48 if realbank is not None else (32 if lr_weight else 12)
                recon, rms=image_loss(pred,y,margin)
                preserve,_=image_loss(pred[:nc],reference,margin)
                clean=(1-anchor)*recon[:nc]+anchor*preserve
                # PSNR weights images equally in log space. Give accurate patches
                # more influence, bounded to keep textured regions represented.
                weights=(.032/(.005+rms)).sqrt().clamp(.65,2.2)
                if realbank is not None:
                    weights[-1]*=.55
                per_patch=torch.cat([clean,recon[nc:]])
                loss=(weights*per_patch).sum()/weights.sum()
                if lr_weight:
                    recover=torch.nn.functional.conv2d(pred[nc:,:,2:-2,2:-2],
                                                       analysis_kernel,stride=4,groups=3)
                    residual=recover.float()-clean_lr[nc:,:,2:-2,2:-2]
                    brightness=(residual*residual.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1)
                    extra=.3*residual.abs().mean()+.7*(brightness.square().mean((1,2))+1e-7).sqrt().mean()
                    loss=loss+lr_weight*extra
        optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params,1.)
        scaler.step(optimizer)
        scaler.update()
        if step%8==0:
            decay=min(.93,1-8/(step+8))
            torch._foreach_lerp_(averaged,params,1-decay)
        acc.append(loss.detach())
        if step%200==0:
            print("step",step,"loss",float(torch.stack(acc).mean()),"elapsed",round(time.monotonic()-start,1),flush=True)
            acc=[]
        if step==40 or step%interval==0 or step==steps:
            record(ema,cases,base,step)
    for p in params:
        p.requires_grad_(False)


def diagnose():
    import cv2
    imgs=R.targets()
    hrs=[a[:a.shape[0]//8*8,:a.shape[1]//8*8] for a in R.fit_hr(38)]
    for sigma in (0,1.6,2.,2.4):
        observations=[R.bicubic(cv2.GaussianBlur(a,(0,0),sigma,borderType=cv2.BORDER_REFLECT)
                                if sigma else a) for a in hrs]
        p=R.profile(observations)
        print("Gaussian HR sigma",sigma,"highest luminance band",
              p["lum_spectrum_6"].mean(),"mean RGB tails",
              p["value_low"].mean(),p["value_high"].mean(),flush=True)
    for i,r,c in [(0,145,279),(4,357,250),(9,195,307)]:
        a=imgs[i]
        local=cv2.GaussianBlur(a.astype(np.float32),(0,0),12,borderType=cv2.BORDER_REPLICATE)
        print("real pixel and 12-LR-pixel neighborhood",i,a[r,c].tolist(),local[r,c].round().tolist())
    R.compare(degrade,30)
    for shape in ((8,8),(8,40),(72,8),(56,96)):
        a=np.random.RandomState(771).randint(0,256,(*shape,3),dtype=np.uint8)
        b=degrade(a)
        assert b.shape==(shape[0]//4,shape[1]//4,3) and b.dtype==np.uint8
        assert np.array_equal(b,degrade(a))


def softened_bank(hrs):
    """Ordinary bicubic observations of optically soft HR training scenes."""
    import cv2
    rng=np.random.RandomState(6183)
    output=[]
    for h in hrs:
        h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        for lo,hi in ((.75,1.35),(1.35,1.95)):
            a=cv2.GaussianBlur(h,(0,0),float(rng.uniform(lo,hi)),borderType=cv2.BORDER_REFLECT)
            pack=lambda im:torch.as_tensor(np.ascontiguousarray(im),device="cuda").permute(2,0,1)
            c=pack(R.bicubic(a))
            output.append((pack(a),c,c))
    return output


def mild_validation(hrs,cases):
    import cv2
    output=[]
    for a,(h,_,_) in zip(hrs,cases):
        a=a[:a.shape[0]//8*8,:a.shape[1]//8*8]
        c=R.to_t(R.bicubic(cv2.GaussianBlur(a,(0,0),1.65,borderType=cv2.BORDER_REFLECT)))
        y=(c*c.new_tensor([.299,.587,.114])[:,None,None]).sum(0,keepdim=True)
        c=R.to_t(R.to_img(y+.83*(c-y)))
        ph,pw=h.shape[-2]//4,h.shape[-1]//4
        tiles=[]
        for fy,fx in ((.28,.31),(.67,.70),(.43,.56)):
            r,col=round(fy*(c.shape[1]-ph)),round(fx*(c.shape[2]-pw))
            tiles.append(c[:,r:r+ph,col:col+pw])
        output.append((h,torch.stack(tiles)))
    return output

def mild_score(model,cases):
    scores=[]
    for h,x in cases:
        db=np.array([R.psnr_y(o,v,border=24) for o,v in zip(model(x),h)])
        scores.append(-10*np.log10(np.mean(10**(-db/10))))
    return float(np.mean(scores))


@torch.no_grad()
def real_training_bank(model):
    """Consensus pseudo-labels from the twenty real observations."""
    import torch.nn.functional as F
    bank=[]
    for img in R.targets():
        x=R.to_t(img)
        h,w=img.shape[:2]
        sr=torch.zeros((3,4*h,4*w),device=x.device)
        for y in range(0,h,152):
            for c in range(0,w,152):
                b,e=min(y+152,h),min(c+152,w)
                y0,c0=max(0,y-20),max(0,c-20)
                tile=x[None,:,y0:min(h,b+20),c0:min(w,e+20)]
                pieces=[]
                for rot in range(4):
                    t=torch.rot90(tile,rot,(-2,-1))
                    pred=model(t.contiguous(memory_format=torch.channels_last))
                    pieces.append(torch.rot90(pred,-rot,(-2,-1)))
                avg=torch.stack(pieces).mean(0)[0]
                sr[:,4*y:4*b,4*c:4*e]=avg[:,4*(y-y0):4*(b-y0),4*(c-c0):4*(e-c0)]
        # Backproject a bounded high-pass residual. Leave low-frequency tone
        # correction to the supervised pairs, where the true colors are known.
        observed=R.to_t(degrade(R.to_img(sr)))
        residual=(x-observed)[None]
        base=F.avg_pool2d(F.pad(residual,(3,3,3,3),mode="reflect"),7,1)
        update=(residual-base).clamp(-3/255,3/255)
        sr=sr+.65*F.interpolate(update,scale_factor=4,mode="bicubic",align_corners=False)[0]
        target=R.to_img(sr)
        pack=lambda a:torch.as_tensor(np.ascontiguousarray(a),device="cuda").permute(2,0,1)
        bank.append((pack(target),pack(R.bicubic(target)),pack(img)))
    return bank


def calibrate_readout():
    """Fit and validate a small residual correction to the last 3x3 convolution."""
    import torch.nn.functional as F
    model=R.load().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(BEST_PATH,map_location='cpu',weights_only=True))
    teacher=R.load().to(memory_format=torch.channels_last)
    hrs=R.fit_hr()
    cases=valset(hrs[38:])
    original=evaluate(teacher,cases)
    previous=evaluate(model,cases)
    def target_cycle():
        rmse=[]
        for a in R.targets():
            h,w=a.shape[:2]
            r,c=(h-160)//4*2,(w-160)//4*2
            inp=R.to_t(a[r:r+160,c:c+160])
            sr=R.to_img(model(inp[None])[0])
            err=R.to_t(degrade(sr))-inp
            dy=(err*err.new_tensor([.299,.587,.114])[:,None,None]).sum(0)[32:-32,32:-32]
            rmse.append(float(dy.square().mean().sqrt()*255))
        return np.mean(rmse)
    prior_cycle=target_cycle()
    weak=mild_validation(hrs[38:],cases)
    prior_mild=mild_score(model,weak)
    bank=train_bank(hrs[:38],1)
    rng=np.random.RandomState(7051)
    conv=model.model[10]
    G,B=R._new(conv.in_channels,3)
    feature=[]
    handle=conv.register_forward_pre_hook(lambda _m,inp:feature.append(inp[0].detach()))
    for _ in range(100):
        x,h,nc,_=batch(bank,rng,6,64,.5)
        sr=model(x)
        baseline=teacher(x[:nc])
        h[:nc]=.55*h[:nc]+.45*baseline
        z=feature.pop()
        for j in range(len(z)):
            # Sample a regular grid inside the valid crop. Every regressor sees
            # all nine feature taps, including at the edge of the fitting region.
            start=24+int(rng.randint(3))
            Z=F.unfold(z[j:j+1,:,start-1:-23,start-1:-23],3,stride=3)[0].T
            err=(h[j]-sr[j])[:,start:-24:3,start:-24:3].flatten(1).T
            assert len(Z)==len(err)
            Z=torch.cat((Z,torch.ones_like(Z[:,:1])),dim=1)
            dy=err@err.new_tensor([.299,.587,.114])
            wt=(.03/(.006+dy.square().mean().sqrt())).clamp(.35,3).square()
            G+=(Z.T@Z).double()*wt
            B+=(Z.T@err).double()*wt
    handle.remove()
    weight,bias=conv.weight.clone(),conv.bias.clone()
    best=float(previous[:,1].mean())
    chosen=None
    for ridge in (.0003,.003):
        sol=R._solve(G,B,ridge)
        for fraction in (.3,.65,1.):
            conv.weight.copy_(weight)
            conv.bias.copy_(bias)
            R._add(conv,sol*fraction)
            scores=evaluate(model,cases)
            improvement=(scores-previous).mean(0)
            change=(scores-original)[:,0]
            print("readout",ridge,fraction,"delta over prior",improvement.round(4),"clean change",change.mean(),flush=True)
            if (change.mean()>=-.70 and improvement[0]>=-.04 and scores[:,1].mean()>best+.012):
                best=float(scores[:,1].mean())
                chosen=(ridge,fraction)
    conv.weight.copy_(weight)
    conv.bias.copy_(bias)
    if chosen:
        ridge,fraction=chosen
        R._add(conv,R._solve(G,B,ridge)*fraction)
        current_cycle=target_cycle()
        print("readout target crop RMSE before/after",prior_cycle,current_cycle,flush=True)
        if current_cycle<=prior_cycle*1.05+.015 and mild_score(model,weak)>=prior_mild-.05:
            R.save(model,"submission/edited.pt")
        else:
            chosen=None
    print("selected readout",chosen,flush=True)


def stress_check(model,original,hrs):
    """Hold out changes in optical width and in the form of tone compression."""
    import cv2
    groups={}
    for h in hrs:
        h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        clean=R.bicubic(h)
        src=degrade(h)
        for key,sigma,kind in (('mild',1.65,'none'),('global',2.05,'global'),('wide',2.4,'local')):
            core=R.to_t(R.bicubic(cv2.GaussianBlur(h,(0,0),sigma,borderType=cv2.BORDER_REFLECT)))
            y=(core*core.new_tensor([.299,.587,.114])[:,None,None]).sum(0,keepdim=True)
            if kind=='global':
                tone=y+.22*(4*y*(1-y)).clamp_min(0).pow(.35)*(y.mean()-y)
                z=tone+.78*(core-y)
            elif kind=='none':
                z=y+.83*(core-y)
            else:
                direct=R.to_t(R.bicubic(cv2.GaussianBlur(h,(0,0),2.05,borderType=cv2.BORDER_REFLECT)))
                z=R.to_t(src)+(core-direct)
            a=R.to_img(z)
            ph,pw=min(88,clean.shape[0]),min(88,clean.shape[1])
            xx,yy=[],[]
            for fy,fx in ((.28,.31),(.67,.70),(.43,.56)):
                r,c=round(fy*(len(a)-ph)),round(fx*(a.shape[1]-pw))
                xx.append(R.to_t(a[r:r+ph,c:c+pw]))
                yy.append(R.to_t(h[4*r:4*(r+ph),4*c:4*(c+pw)]))
            xx=torch.stack(xx)
            row=[]
            for net in (original,model):
                db=np.array([R.psnr_y(o,v,border=24) for o,v in zip(net(xx),yy)])
                row.append(-10*np.log10(np.mean(10**(-db/10))))
            groups.setdefault(key,[]).append(row)
    for key,rows in groups.items():
        values=np.asarray(rows)
        print("stress",key,"mean original/edited",values.mean(0).round(3),"mean gain",round(np.diff(values,axis=1).mean(),3),flush=True)


def balanced_calibration():
    """Calibrate the last convolution with explicit soft-clean and mild-source examples."""
    import cv2
    import torch.nn.functional as F
    model=R.load().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(BEST_PATH,map_location='cpu',weights_only=True))
    teacher=R.load().to(memory_format=torch.channels_last)
    hrs=R.fit_hr()
    held=hrs[38:]
    normal=valset(held)
    mild=mild_validation(held,normal)
    soft_eval=[]
    for s in (.8,1.6):
        data=[cv2.GaussianBlur(h,(0,0),s,borderType=cv2.BORDER_REFLECT) for h in held]
        soft_eval.append([(h,c) for h,c,_ in valset(data)])
    def measures(net):
        return np.r_[evaluate(net,normal).mean(0),mild_score(net,mild),
                     [mild_score(net,ss) for ss in soft_eval]]
    initial=measures(model)
    bank=train_bank(hrs[:38],1)
    soft=softened_bank(hrs[:38])
    light=[]
    for h in hrs[:38]:
        a=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        c=R.to_t(R.bicubic(cv2.GaussianBlur(a,(0,0),1.65,borderType=cv2.BORDER_REFLECT)))
        y=(c*c.new_tensor([.299,.587,.114])[:,None,None]).sum(0,keepdim=True)
        pack=lambda v:torch.from_numpy(np.ascontiguousarray(v)).to('cuda').permute(2,0,1)
        lr=pack(R.to_img(y+.83*(c-y)))
        light.append((pack(a),lr,lr))
    rng=np.random.RandomState(983)
    conv=model.model[10]
    equations=[R._new(conv.in_channels,3) for _ in range(4)]
    seen=[]
    hook=conv.register_forward_pre_hook(lambda m,inp:seen.append(inp[0].detach()))
    for _ in range(100):
        x0,h0,_,_=batch(bank,rng,5,64,.4)
        x1,h1,_,_=batch(soft,rng,2,64,1)
        x2,h2,_,_=batch(light,rng,1,64,0)
        x=torch.cat((x0,x1,x2))
        truth=torch.cat((h0,h1,h2))
        sr=model(x)
        old=teacher(x)
        z=seen.pop()
        for j,domain in enumerate((0,0,1,1,1,2,2,3)):
            G,B=equations[domain]
            start=24+int(rng.randint(3))
            Z=F.unfold(z[j:j+1,:,start-1:-23,start-1:-23],3,stride=3)[0].T
            Z=torch.cat([Z,torch.ones_like(Z[:,:1])],1)
            crop=lambda v:v[j,:,start:-24:3,start:-24:3].flatten(1).T
            label=crop(truth)
            baseline=crop(old)
            residual=label-crop(sr)
            if domain in (0,2):
                reference_error=label-baseline
                residual-= (.70 if domain==2 else .40)*reference_error
            else:
                reference_error=residual
            dy=reference_error@Z.new_tensor([.299,.587,.114])
            wt=(.03/(.007+dy.square().mean().sqrt())).clamp(.45,3.).square()
            G+=(Z.T@Z).double()*wt
            B+=(Z.T@residual).double()*wt
    hook.remove()
    oldw,oldb=conv.weight.clone(),conv.bias.clone()
    best=0.
    winner=None
    criterion=np.array([.10,1.,.24,.04,.016])
    for scale in (.25,1.):
        # Solve once per weighting of the soft-clean equations.
        coeff=(1.,1.,scale,1.)
        G=sum(c*g for c,(g,b) in zip(coeff,equations))
        B=sum(c*b for c,(g,b) in zip(coeff,equations))
        sol=R._solve(G,B,.0006)
        for f in (.35,.7,1.):
            conv.weight.copy_(oldw)
            conv.bias.copy_(oldb)
            R._add(conv,sol*f)
            delta=measures(model)-initial
            merit=delta@criterion
            print("balanced readout",scale,f,"changes [clean,nominal,mild,soft.8,soft1.6]",
                  delta.round(3),flush=True)
            if (delta[0]>=-.035 and delta[1]>=-.065 and delta[2]>=-.04
                    and delta[3]>=-.10 and delta[4]>=-.30 and merit>best+.012):
                best=merit
                winner=(scale,f,sol.clone())
    conv.weight.copy_(oldw)
    conv.bias.copy_(oldb)
    if winner is not None:
        before=real_checks(model)[:,0].mean()
        R._add(conv,winner[2]*winner[1])
        after=real_checks(model)[:,0].mean()
        print("balanced calibration round trip",before,after,flush=True)
        if after<=1.06*before:
            R.save(model,"submission/edited.pt")
            print("accepted balanced readout",winner[:2],flush=True)
            return True
    print("kept previous readout",flush=True)
    return False


def run_stage(stage, config):
    global best_gain,robust_cases,robust_base,nominal_floor
    robust_cases=None
    nominal_floor=-float("inf")
    torch.manual_seed(3100+stage)
    model=R.load().to(memory_format=torch.channels_last)
    teacher=R.load().to(memory_format=torch.channels_last)
    hrs=R.fit_hr()
    cases=valset(hrs[38:])
    base=evaluate(teacher,cases)
    BEST_PATH.parent.mkdir(exist_ok=True)
    if stage==0:
        best_gain=0.
        R.save(model,"submission/edited.pt")
    else:
        model.load_state_dict(torch.load(BEST_PATH,map_location='cpu',weights_only=True))
        best_gain=float((evaluate(model,cases)-base).mean(0)[1])
    print("stage",stage,"original PSNR",base.mean(0),"previous gain",best_gain,flush=True)
    if stage==2:
        nominal_floor=best_gain-.30
        robust_cases=mild_validation(hrs[38:],cases)
        robust_base=mild_score(teacher,robust_cases)
        best_gain+=.24*(mild_score(model,robust_cases)-robust_base)
    bank=train_bank(hrs[:38],stage)
    realbank=real_training_bank(model) if stage==2 else None
    softbank=softened_bank(hrs[:38]) if stage==2 else None
    refine(model,teacher,bank,cases,base,seed=3100+stage,realbank=realbank,softbank=softbank,**config)

def verify():
    net=R.load().to(memory_format=torch.channels_last)
    hrs=R.fit_hr()[38:]
    reports={}
    for label in ("original","edited"):
        if label=="edited":
            net.load_state_dict(torch.load(BEST_PATH,map_location='cpu',weights_only=True),strict=True)
            assert all(torch.isfinite(p).all().item() for p in net.parameters())
            print("strict reload; finite parameters",sum(p.numel() for p in net.parameters()),flush=True)
        scores=full_scores(net,hrs)
        checks=real_checks(net)
        reports[label]=scores
        print(label,"full bicubic/source PSNR",scores.round(3).tolist(),"means",scores.mean(0),flush=True)
        print(label,"target cycle RMSE and bias",checks.round(3).tolist(),"means",checks.mean(0),flush=True)
    delta=reports["edited"]-reports["original"]
    leave_one_out=(delta.sum(0)-delta)/(len(delta)-1)
    print("full per-image changes [bicubic, source]",delta.round(3).tolist(),flush=True)
    print("mean gains",delta.mean(0).round(3),"leave-one-out mean range",
          leave_one_out.min(0).round(3),leave_one_out.max(0).round(3),flush=True)
    teacher=R.load().to(memory_format=torch.channels_last)
    stress_check(net,teacher,hrs)
    import cv2
    for sigma in (.8,1.6):
        soft=[cv2.GaussianBlur(h,(0,0),sigma,borderType=cv2.BORDER_REFLECT) for h in hrs]
        cases=valset(soft)
        changes=evaluate(net,cases)-evaluate(teacher,cases)
        print("soft ordinary HR sigma",sigma,"mean bicubic/source gain",changes.mean(0).round(3),
              "individual bicubic",changes[:,0].round(2),flush=True)

CONFIGS=[
    dict(steps=4200,rate=1.05e-4,endrate=2e-5,bs=12,psize=48,share=.42,interval=350,anchor=.35),
    dict(steps=3200,rate=4e-5,endrate=7e-6,bs=12,psize=60,share=.33,interval=400,anchor=.40,lr_weight=.18),
    dict(steps=2400,rate=4e-5,endrate=4e-6,bs=8,psize=80,share=.375,interval=300,anchor=.42,lr_weight=.14),
]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",type=int,choices=range(len(CONFIGS)))
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    marker=Path("work/adaptation_stage.txt")
    if args.verify:
        verify()
        return
    stage=args.stage
    if stage is None:
        stage=int(marker.read_text()) if marker.exists() else 0
    if stage==0:
        diagnose()
    if stage < len(CONFIGS):
        run_stage(stage,CONFIGS[stage])
        if stage==2:
            calibrate_readout()
            balanced_calibration()
        marker.parent.mkdir(exist_ok=True)
        marker.write_text(str(stage+1))
    if stage>=len(CONFIGS)-1:
        verify()

if __name__=="__main__":
    main()
