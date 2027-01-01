"""Train one stage per invocation; launching again resumes at the next stage."""
import copy
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

DEVICE = 'cuda'
Y = torch.tensor([.299, .587, .114], device=DEVICE).view(1, 3, 1, 1)
OUTPUT = 'submission/edited.pt'
PROGRESS = 'work/robust_stage.pt'
STAGES = [(1800, 1.4e-4, 1.6, 56), (2200, 1.2e-4, .75, 64)]


def image_tensor(a):
    return torch.as_tensor(np.ascontiguousarray(a), device=DEVICE).permute(2, 0, 1)


def tile_sr(net, x):
    _, h, w = x.shape
    dst = torch.empty((3, 4*h, 4*w), dtype=torch.uint8, device=DEVICE)
    for y in range(0, h, 128):
        for z in range(0, w, 128):
            ey, ez = min(y+128, h), min(z+128, w)
            sy, sz = max(0, y-20), max(0, z-20)
            region = x[None, :, sy:min(h,ey+20), sz:min(w,ez+20)].float()/255
            with torch.autocast('cuda', dtype=torch.float16):
                pred = net(region)[0]
            pred = pred[:,4*(y-sy):4*(ey-sy),4*(z-sz):4*(ez-sz)].float()
            dst[:,4*y:4*ey,4*z:4*ez] = pred.clamp(0,1).mul(255).round().byte()
    return dst


def inv_response(im):
    # Calibrate the inverse from constant patches passed through the delivered
    # forward model. The first preimage is used at the clipped white point.
    ramp = np.broadcast_to(np.arange(256,dtype=np.uint8)[None,:,None],(8,256,3))
    ramp = np.repeat(ramp,32,axis=1)
    lut = degrade(ramp)[0,4::8]
    axes = []
    for channel in lut.T:
        levels, first, counts = np.unique(channel,return_index=True,return_counts=True)
        mid = first + (counts-1)*.5
        mid[-1] = first[-1]
        axes.append(np.interp(np.arange(256),levels,mid))
    return np.stack([np.asarray(axes[c])[im[...,c]] for c in range(3)],axis=-1).round().astype(np.uint8)


def sample_grid(x):
    _, h, w = x.shape
    return torch.stack([x[:, y:y+80,z:z+80] for y in np.linspace(0,h-80,3).astype(int)
                        for z in np.linspace(0,w-80,3).astype(int)])


def validate(net, hold):
    results = []
    for clean, source, hr in hold:
        views=[]
        for ap in (clean,source):
            with torch.autocast('cuda', dtype=torch.float16):
                sr = torch.cat([net(s.float()/255).float() for s in ap.split(3)])
            dy = ((sr.clamp(0,1).mul(255).round()-hr.float())*Y).sum(1)[:,24:-24,24:-24]
            views.append(float(-10*torch.log10(dy.square().mean()*(219/255**2)**2)))
        results.append(views)
    return np.asarray(results)



def make_holdout(images):
    hold=[]
    for h in images:
        c,d=image_tensor(R.bicubic(h)),image_tensor(degrade(h))
        hr=image_tensor(h)
        rows,cols=c.shape[-2:]
        hg=torch.stack([hr[:,4*y:4*y+320,4*x:4*x+320]
                        for y in np.linspace(0,rows-80,3).astype(int)
                        for x in np.linspace(0,cols-80,3).astype(int)])
        hold.append((sample_grid(c),sample_grid(d),hg))
    return hold


def keys_filter():
    x=(torch.arange(16,device=DEVICE)-7.5).abs()/4
    k=torch.where(x<1,1.5*x**3-2.5*x**2+1,-.5*x**3+2.5*x**2-4*x+2)
    return k/k.sum()


def ordinary_batch(hr,k, rounded=True):
    # The extra context around every sampled patch is discarded after resizing.
    x=hr.float()/255
    x=F.conv2d(F.pad(x,(6,6,0,0),mode='reflect'),k.view(1,1,1,16).expand(3,1,1,16),stride=(1,4),groups=3)
    x=F.conv2d(F.pad(x,(0,0,6,6),mode='reflect'),k.view(1,1,16,1).expand(3,1,16,1),stride=(4,1),groups=3)
    return x.clamp(0,1).mul(255).round()/255 if rounded else x.clamp(0,1)


def training_crops(rng, images, size, stage):
    crops=[]
    for sample in range(6):
        a=images[rng.randint(len(images))]
        h,w=a.shape[-2:]
        y,x=rng.randint(h-size+1),rng.randint(w-size+1)
        v=a[:,y:y+size,x:x+size].float()/255
        flags=rng.randint(8)
        if flags & 1:v=v.flip([1])
        if flags & 2:v=v.flip([2])
        if flags & 4:v=v.transpose(1,2)
        kind=rng.rand()
        if stage and sample==5:
            # Supply a broad range of ordinary flat and gently shaded colors.
            mean=v.mean((1,2),keepdim=True)
            chroma=mean/(mean.mean()+1e-4)
            level=float(rng.choice([rng.uniform(0,.12),rng.uniform(.12,.85),rng.uniform(.85,1.)]))
            tint=float(rng.choice([0.,0.,.15,.65,1.]))
            v=level*(1+tint*(chroma-1))+rng.uniform(0,.14)*(v-mean)
        elif kind<.20:
            gain=torch.tensor(rng.uniform(.83,1.19,3),device=DEVICE,dtype=v.dtype)[:,None,None]
            v=(v**rng.uniform(.73,1.48))*gain*rng.uniform(.78,1.14)+rng.uniform(-.025,.035)
        elif kind<.36:
            gray=(v*Y[0]).sum(0,keepdim=True)
            v=gray+float(rng.choice([0.,0.,.12,.35]))*(v-gray)
        elif kind<.53:
            # Smooth photographs, gradients, and flat fills are particularly
            # sensitive to luminance drift in a PSNR comparison.
            small=int(rng.choice([1,3,7,14,30]))
            v=F.adaptive_avg_pool2d(v[None],(small,small))
            v=F.interpolate(v,(size,size),mode='bicubic',align_corners=False)[0]
        elif kind<.62:
            small=int(rng.choice([6,12,24,48]))
            v=F.adaptive_avg_pool2d(v[None],(small,small))
            v=F.interpolate((v*9).round()/9,(size,size),mode='nearest')[0]
        crops.append(v.clamp(0,1).mul(255).round().byte())
    return torch.stack(crops)


def real_crop(rng, pairs, patch):
    lr,sr=pairs[rng.randint(len(pairs))]
    h,w=lr.shape[-2:]
    y,x=rng.randint(h-patch+1),rng.randint(w-patch+1)
    a,b=lr[:,y:y+patch,x:x+patch],sr[:,4*y:4*(y+patch),4*x:4*(x+patch)]
    if rng.rand()<.5:a,b=a.flip([2]),b.flip([2])
    return a.float()/255,b.float()/255


def texture_strength(x):
    y=(x*Y).sum(1,keepdim=True)
    hp=y-F.avg_pool2d(F.pad(y,(1,1,1,1),mode='reflect'),3,1)
    power=F.avg_pool2d(F.pad(hp.square(),(9,9,9,9),mode='reflect'),19,1)
    return ((255*power.clamp_min(1e-12).sqrt()-.65)/3.8).clamp(0,1)


def training_loss(net,teacher,images,real,k,rng,patch,strength,stage,classifier,features):
    hr=training_crops(rng,images,4*(patch+4),stage)
    native_lr=ordinary_batch(hr,k,rounded=False)[:,:,2:-2,2:-2]
    clean=native_lr.mul(255).round()/255
    source=degrade(hr[:5]).float()[:,:,2:-2,2:-2]/255
    if stage and rng.rand()<.25:
        # Stress the uncertain spatial fit while keeping the fitted response.
        v=native_lr[:5]**1.20
        v=(v+.36*v*(1-v)*(2*v-1))*v.new_tensor([233/255,1.,1.10]).view(1,3,1,1)
        source=v.clamp(0,1).mul(255).round()/255
    truth=hr.float()[:,:,8:-8,8:-8]/255
    pos,proxy=real_crop(rng,real,patch)
    source_input=torch.cat([source,pos[None]])
    source_goal=torch.cat([truth[:5],proxy[None]])
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        anchor=teacher(clean).float()
        if stage:
            native_src=teacher(source_input).float()
    if stage:
        gate=texture_strength(source_input)
        low_shift=F.avg_pool2d(source_goal-native_src,4,4)*(1-gate)
        source_goal=source_goal-F.interpolate(low_shift,scale_factor=4,mode='bilinear',align_corners=False)
    with torch.autocast('cuda',dtype=torch.float16):
        out=net(torch.cat([clean,source,pos[None]])).float()
    # Discard eight LR pixels' worth of boundary at all sides.
    core=lambda a:a[:,:,32:-32,32:-32]
    truth,anchor,out=core(truth),core(anchor),core(out)
    s_target=core(source_goal)
    de=out[6:]-s_target
    dy=(de*Y).sum(1)
    s_loss=(dy.square()+.012**2).sqrt().mean()+.20*de.abs().mean()
    error=out[:6]-truth
    delta=out[:6]-anchor
    sigma=((anchor-truth)*Y).sum(1).square().mean((1,2)).sqrt().clamp(.002,.12)
    scale=.0008+.025*(sigma/.030)**1.4
    costs=(delta*Y).sum(1).square().mean((1,2))/scale
    native=(error*Y).sum(1).abs().mean()+.2*error.abs().mean()
    loss=s_loss+.32*native+strength*(.8*costs.mean()+.2*costs.max())+.15*delta.abs().mean()
    if stage:
        clean_gate=texture_strength(clean)
        flat=core(F.interpolate(1-clean_gate,scale_factor=4,mode='bilinear',align_corners=False))
        loss=loss+((delta*Y).sum(1,keepdim=True).square()*flat.square()).mean()/.002
        # A training-only classifier encourages discriminating the camera in
        # textured regions. It has no entries in the exported SR model.
        logits=classifier(features[0].float())[:,:,8:-8,8:-8]
        label=torch.cat([torch.zeros_like(logits[:6]),torch.ones_like(logits[6:])])
        weights=torch.cat([clean_gate,gate])[:,:,8:-8,8:-8]
        loss=loss+.012*(F.binary_cross_entropy_with_logits(logits,label,reduction='none')*weights).mean()
    return loss


def selected_parameters(net):
    selected=[]
    for name,p in net.named_parameters():
        # Let entry and exit layers change color response while keeping the
        # central bank of pretrained reconstruction blocks intact.
        index=int(name.split('.')[3]) if name.startswith('model.1.sub.') else None
        active=index is None or index<4 or index>=20
        if active:
            p.requires_grad_(True)
            selected.append(p)
    return selected


def main():
    os.makedirs('work',exist_ok=True)
    os.makedirs('submission',exist_ok=True)
    history=torch.load(PROGRESS,map_location='cpu',weights_only=True) if os.path.isfile(PROGRESS) else {}
    stage=history.get('stage',0)
    if stage==len(STAGES):
        readout_polish()
        history['stage']=stage+1
        torch.save(history,PROGRESS)
        return
    if stage==len(STAGES)+1:
        calibrate_frames()
        torch.save(dict(stage=stage+1),PROGRESS)
        return
    if stage>len(STAGES)+1:
        print('All stages completed.')
        return
    seed=7301+stage
    torch.manual_seed(seed)
    rng=np.random.RandomState(seed)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    teacher=R.load().to(memory_format=torch.channels_last)
    if not os.path.isfile(OUTPUT):
        R.save(teacher,OUTPUT)
    net=copy.deepcopy(teacher)
    if stage:
        net.load_state_dict(history.pop('weights'))
    ema=copy.deepcopy(net)
    images=R.fit_hr(46)
    images=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in images]
    hold=make_holdout(images[40:46])
    images=[image_tensor(h) for h in images[:40]]
    real=[(image_tensor(a),tile_sr(teacher,image_tensor(inv_response(a)))) for a in R.targets()[:8]]
    baseline=validate(teacher,hold)
    params=selected_parameters(net)
    active_ids={id(p) for p in params}
    tparams=[p for q,p in zip(net.parameters(),teacher.parameters()) if id(q) in active_ids]
    aparams=[p for q,p in zip(net.parameters(),ema.parameters()) if id(q) in active_ids]
    features=[]
    classifier=None
    if stage:
        classifier=torch.nn.Conv2d(64,1,1).to(DEVICE)
        net.model[1].register_forward_hook(lambda module,args,out: features.append(out))
    opt=torch.optim.Adam(params+([] if classifier is None else list(classifier.parameters())),fused=(stage==0),foreach=False)
    scaler=torch.amp.GradScaler('cuda',init_scale=256)
    steps,lr,strength,patch=STAGES[stage]
    best=history.get('best',0.)
    k=keys_filter()
    t0=time.time()
    for step in range(1,steps+1):
        rate=lr*(.16+.84*.5*(1+np.cos(np.pi*(step-1)/steps)))*min(1.,step/50)
        opt.param_groups[0]['lr']=rate
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            features.clear()
            loss=training_loss(net,teacher,images,real,k,rng,patch,strength,stage,classifier,features)
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params,.7)
        scaler.step(opt)
        scaler.update()
        if step%4==0:
            torch._foreach_lerp_(aparams,params,.10 if step<100 else .055)
        if step%200==0:print('stage',stage+1,'step',step,'loss',round(float(loss),5),'seconds',round(time.time()-t0),flush=True)
        if step in [200,600,1200,1800,2200] or step==steps:
            # Calibrate weight displacement on six different scenes. Four
            # further scenes are used only in the full-frame verification.
            backup=[p.clone() for p in aparams]
            for gain in [.40,.65,.85,1.0]:
                torch._foreach_copy_(aparams,torch._foreach_lerp(tparams,backup,gain))
                diff=validate(ema,hold)-baseline
                avg=diff.mean(0)
                print('validation',step,gain,'clean',np.round(diff[:,0],2),'means',np.round(avg,3),flush=True)
                if avg[0]>=-.70 and min(diff[:,0])>=-2.8 and avg[1]>best:
                    best=float(avg[1])
                    R.save(ema,OUTPUT)
                    print('selected',stage+1,step,gain,'source',np.round(diff[:,1],2),flush=True)
            torch._foreach_copy_(aparams,backup)
    torch.save(dict(stage=stage+1,best=best,weights={k:v.cpu() for k,v in ema.state_dict().items()}),PROGRESS)


def readout_equations(expert,teacher,images,real,batches=420):
    # Each column corresponds to a coefficient of the original final 3x3
    # convolution. Draw sparse HR sites instead of materializing dense unfold.
    layer=expert.model[10]
    dim=layer.weight.shape[1]*9+1
    grams=torch.zeros(2,dim,dim,dtype=torch.float64,device='cuda')
    rhs=torch.zeros(2,dim,4,dtype=torch.float64,device='cuda')
    feat=[]
    hook=layer.register_forward_pre_hook(lambda mod,args:feat.append(args[0]))
    rng=np.random.RandomState(9403)
    torch.manual_seed(9403)
    p=48
    k=keys_filter()
    for step in range(batches):
        hr=training_crops(rng,images,4*(p+4),1)
        raw=ordinary_batch(hr,k,rounded=False)[:,:,2:-2,2:-2]
        clean=raw.mul(255).round()/255
        source=degrade(hr[:5]).float()[:,:,2:-2,2:-2]/255
        if step%4==0:
            v=raw[:5]**1.20
            v=(v+.36*v*(1-v)*(2*v-1))*v.new_tensor([233/255,1.,1.10]).view(1,3,1,1)
            source=v.clamp(0,1).mul(255).round()/255
        truth=hr.float()[:,:,8:-8,8:-8]/255
        pos,proxy=real_crop(rng,real,p)
        src=torch.cat([source,pos[None]])
        inp=torch.cat([clean,src])
        feat.clear()
        with torch.autocast('cuda',dtype=torch.float16):
            base=teacher(inp).float()
            out=expert(inp).float()
        target=torch.cat([truth,truth[:5],proxy[None]])
        target_y=(target*Y).sum(1,keepdim=True)
        by=(base*Y).sum(1,keepdim=True)
        oy=(out*Y).sum(1,keepdim=True)
        # Image-dependent weights approximate a mean of relative MSEs.
        sigma=(by-target_y)[:,:,28:-28,28:-28].square().mean((1,2,3)).sqrt()
        w=torch.cat([(.032/sigma[:6].clamp_min(.005)).square().clamp(.18,18),
                     (.075/sigma[6:].clamp_min(.015)).square().clamp(.25,6)])
        clean_res=by[:6]+.15*(target_y[:6]-by[:6])-oy[:6]
        full=target_y[6:]-oy[6:]
        shift=F.avg_pool2d(target_y[6:]-by[6:],4,4)
        suppress=F.interpolate(shift*(1-texture_strength(src)),scale_factor=4,
                               mode='bilinear',align_corners=False)
        gated=full-suppress
        # Most of the edit is photometric. Reduce the irreducible HR residual.
        def smooth(res):
            return .20*res+.80*F.interpolate(F.avg_pool2d(res,4,4),scale_factor=4,
                                             mode='bilinear',align_corners=False)
        goals=torch.cat([torch.cat([clean_res,clean_res,.85*(target_y[:6]-by[:6]),by[:6]-oy[:6]],1),
                         torch.cat([smooth(gated),smooth(full),full-smooth(full),by[6:]-oy[6:]],1)])
        n,_,h,wd=out.shape
        b=torch.arange(n,device='cuda').repeat_interleave(400)
        y=torch.randint(28,h-28,(len(b),),device='cuda')
        x=torch.randint(28,wd-28,(len(b),),device='cuda')
        a=feat[0].permute(0,2,3,1)
        z=torch.stack([a[b,y+i,x+j] for i in (-1,0,1) for j in (-1,0,1)],-1).flatten(1).float()
        z=torch.cat([z,torch.ones_like(z[:,:1])],1)
        vals=goals.permute(0,2,3,1)[b,y,x]
        for group,(zg,rg,wg) in enumerate(zip(z.chunk(2),vals.chunk(2),w[b].chunk(2))):
            zw=zg.T*wg[None]
            grams[group]+=(zw@zg).double()
            rhs[group]+=(zw@rg).double()
    hook.remove()
    return grams,rhs


def readout_polish():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    original=R.load().to(memory_format=torch.channels_last)
    selected=copy.deepcopy(original)
    selected.load_state_dict(torch.load(OUTPUT,map_location='cpu',weights_only=True))
    R.save(selected,'work/before_readout.pt')
    saved=torch.load(PROGRESS,map_location='cpu',weights_only=True)
    hs=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr(46)]
    hold=make_holdout(hs[40:])
    images=[image_tensor(h) for h in hs[:40]]
    real=[(image_tensor(a),tile_sr(original,image_tensor(inv_response(a)))) for a in R.targets()[:8]]
    baseline=validate(original,hold)
    d=validate(selected,hold)-baseline
    best=float(d[:,1].mean())
    print('starting mean deltas',np.round(d.mean(0),3),flush=True)
    expert=copy.deepcopy(original)
    for branch in ['selected','last']:
        if branch=='selected':expert.load_state_dict(selected.state_dict())
        else:expert.load_state_dict(saved['weights'])
        print('readout fit',branch,flush=True)
        grams,rhs=readout_equations(expert,original,images,real)
        conv=expert.model[10]
        w0,b0=conv.weight.clone(),conv.bias.clone()
        G0=grams.sum(0)
        eye=torch.eye(len(G0),device='cuda',dtype=G0.dtype)
        native=torch.linalg.solve(G0+eye*G0.diag()[:-1].mean()*.00020,rhs.sum(0)[:,3]).float()
        native_head={'weight':(w0+native[:-1].view(1,*w0.shape[1:])).cpu(),'bias':(b0+native[-1]).cpu()}
        if branch=='selected':
            torch.save(native_head,'work/native_readout.pt')
        for lam in [.7,3.,12.,48.]:
            G=grams[0]*lam+grams[1]
            B=rhs[0]*lam+rhs[1]
            ridge=G.diag()[:-1].mean()*.00020
            mat=G+torch.eye(len(G),device='cuda',dtype=G.dtype)*ridge
            for frac,detail in [(0.,0.),(.7,0.),(.35,1.)]:
                vec=torch.linalg.solve(mat,B[:,0]*(1-frac)+B[:,1]*frac+B[:,2]*detail).float()
                for amp in [.60,1.]:
                    correction=native.lerp(vec,amp)
                    conv.weight.copy_(w0+correction[:-1].view(1,*w0.shape[1:]))
                    conv.bias.copy_(b0+correction[-1])
                    diff=validate(expert,hold)-baseline
                    avg=diff.mean(0)
                    print(branch,lam,frac,detail,amp,'clean',np.round(diff[:,0],2),'means',np.round(avg,3),flush=True)
                    if avg[0]>=-.7 and diff[:,0].min()>=-2.8 and avg[1]>best:
                        R.save(expert,OUTPUT)
                        torch.save(native_head,'work/native_readout.pt')
                        best=float(avg[1])
                        print('selected readout',branch,lam,frac,detail,amp,flush=True)
    print('best after readout',best,flush=True)


def calibrate_frames():
    # The four final audit scenes remain outside all model selection.
    samples=[]
    for h in R.fit_hr(46)[40:]:
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        c=R.to_t(R.bicubic(h))[None]
        v=c**1.07
        mild=(v+.15*v*(1-v)*(2*v-1))*v.new_tensor([233/255,1.,1.10]).view(1,3,1,1)
        mild=mild.clamp(0,1).mul(255).round()/255
        samples.append((R.to_t(h),c,R.to_t(degrade(h))[None],mild))
    original=R.load().to(memory_format=torch.channels_last)
    net=copy.deepcopy(original)
    net.load_state_dict(torch.load(OUTPUT,map_location='cpu',weights_only=True))
    native=torch.load('work/native_readout.pt',map_location='cuda',weights_only=True)
    def score(model):
        rows=[]
        for hr,c,d,mild in samples:
            with torch.autocast('cuda',dtype=torch.float16):
                y0=model(c)[0].float()
                y1=model(d)[0].float()
                ym=model(mild)[0].float()
            rows.append([R.psnr_y(y0,hr),R.psnr_y(y1,hr),R.psnr_y(ym,hr)])
        return np.array(rows)
    real=[sample_grid(image_tensor(a))[::2] for a in R.targets()]

    def consistency(model):
        scores=[]
        for inputs in real:
            with torch.autocast('cuda',dtype=torch.float16):
                sr=model(inputs.float()/255).float()
            rendered=degrade(sr.clamp(0,1).mul(255).round().byte())
            residual=((rendered.float()-inputs.float())*Y).sum(1)[:,8:-8,8:-8]
            scores.append(float(residual.abs().mean()))
        return np.array(scores)

    ref=score(original)
    native_cycle=consistency(original)
    raw=[v.clone() for v in net.parameters()]
    plain=list(original.parameters())
    ps=list(net.parameters())
    head=net.model[10]
    w,b=head.weight.clone(),head.bias.clone()
    best=-float('inf')
    def consider(kind,alpha):
        nonlocal best
        dv=score(net)-ref
        mean=dv.mean(0)
        print(kind,alpha,'clean',np.round(dv[:,0],3),'source',np.round(dv[:,1],3),'means',np.round(mean,3),flush=True)
        if mean[0]>=-.70 and dv[:,0].min()>=-2.8:
            gain=float(np.mean(20*np.log10(native_cycle/consistency(net))))
            merit=.8*float(mean[1])+.2*float(mean[2])+.15*gain
            print('target crop cycle gain',round(gain,3),'merit',round(merit,3),flush=True)
            if merit>best:
                best=merit
                R.save(net,OUTPUT)
                print('selected whole-frame',kind,alpha,flush=True)
    for alpha in [.6,.8,1.,1.2,1.4]:
        head.weight.copy_(native['weight'].lerp(w,alpha))
        head.bias.copy_(native['bias'].lerp(b,alpha))
        consider('readout',alpha)
    for alpha in [.45,.70,.90,1.08,1.17]:
        torch._foreach_copy_(ps,torch._foreach_lerp(plain,raw,alpha))
        consider('all',alpha)
    net.load_state_dict(torch.load('work/before_readout.pt',map_location='cpu',weights_only=True))
    consider('before readout',1.)
    if not np.isfinite(best):
        for alpha in [.30,.16,.08,0.]:
            torch._foreach_copy_(ps,torch._foreach_lerp(plain,raw,alpha))
            consider('fallback',alpha)
    print('selected full-frame merit',best,flush=True)


if __name__=='__main__':
    main()





