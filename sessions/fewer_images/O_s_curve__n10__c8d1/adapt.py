"""Source adaptation. Run in successive foreground jobs until the final stage."""
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

CHECKPOINT = "work/training.pt"
OUTPUT = "submission/edited.pt"
# Each boundary is a complete, resumable GPU invocation.
STAGES = (1600, 3300, 5000, 6800, 8600)
TRAIN_COUNT = 36


def as_bytes(im):
    return torch.from_numpy(np.ascontiguousarray(im)).cuda().permute(2, 0, 1)


def make_pairs(seed):
    rng = np.random.RandomState(seed)
    original, varied = [], []
    for hr in R.fit_hr()[:TRAIN_COUNT]:
        h = np.ascontiguousarray(hr[:hr.shape[0]//8*8, :hr.shape[1]//8*8])
        def add(im, dest):
            dest.append((as_bytes(im), as_bytes(R.bicubic(im)), as_bytes(degrade(im))))
        add(h, original)
        # Vary scene contrast, brightness and optical focus before either pipeline.
        for variant in range(3 if seed>=5031 else 2):
            x = R.to_t(h)[None]
            if variant == 1 or rng.rand() < .35:
                rad = float(rng.uniform(.65, 2.9))
                u = torch.arange(-9, 10, device='cuda')
                k = torch.exp(-.5*(u/rad).square())
                k = k/k.sum()
                x = F.conv2d(F.pad(x,(9,9,0,0),'reflect'), k.reshape(1,1,1,-1).expand(3,1,1,-1),groups=3)
                x = F.conv2d(F.pad(x,(0,0,9,9),'reflect'), k.reshape(1,1,-1,1).expand(3,1,-1,1),groups=3)
            if seed>=5031 and variant==2:
                scale=rng.uniform(.50,1.30)
                shape=tuple(max(256,round(n*scale/8)*8) for n in x.shape[-2:])
                x=F.interpolate(x,size=shape,mode='bicubic',align_corners=False,antialias=True).clamp(0,1)
            gamma = float(rng.uniform(.65, 1.8))
            offset = float(rng.uniform(-.6,.6))
            x = torch.sigmoid(torch.logit(x.clamp(1e-6,1-1e-6))*gamma + offset)
            add(R.to_img(x[0]), varied)
    return original, varied


def inverse_lut():
    # Measure the scalar response using constant strips of the actual simulator.
    levels = np.arange(256,dtype=np.uint8).repeat(32)
    chart = np.broadcast_to(levels[None,:,None],(16,len(levels),3)).copy()
    vals = degrade(chart)[2,4::8,0]
    # Average the HR codes for each observable LR code; interpolate skipped codes.
    bins = np.unique(vals)
    means = np.array([np.where(vals==v)[0].mean() for v in bins])
    return torch.tensor(np.interp(np.arange(256),bins,means)/255.,device='cuda',dtype=torch.float32)


def real_pairs():
    lut = inverse_lut()
    target, clean = [], []
    for im in R.targets():
        d = as_bytes(im)
        latent = lut[d.long()][None]
        # The ordinary teacher expects a sharper LR input. Use only the low
        # frequencies of this proxy as supervision on the ten unpaired scenes.
        sm=F.avg_pool2d(F.pad(latent,(1,1,1,1),'reflect'),3,1)
        proxy=(latent+.23*(latent-sm)).clamp(0,1)[0]
        target.append((d, (proxy*255).round().byte()))
        h=np.ascontiguousarray(im[:im.shape[0]//4*4,:im.shape[1]//4*4])
        clean.append((as_bytes(h),as_bytes(R.bicubic(h))))
    return target, clean


def augment(lr, hr, rng):
    if rng.rand()<.5: lr,hr=lr.flip([1]),hr.flip([1])
    if rng.rand()<.5: lr,hr=lr.flip([2]),hr.flip([2])
    if rng.rand()<.5: lr,hr=lr.transpose(1,2),hr.transpose(1,2)
    if rng.rand()<.35:
        col=rng.permutation(3).tolist()
        lr,hr=lr[col],hr[col]
    return lr,hr


def ordinary_background(hr, rng, graphics=False):
    """Generate difficult ordinary negatives from colors and crops of training HR."""
    edge = hr.shape[-1]
    h = hr[None].float()/255
    style = rng.randint(7 if graphics else 5)
    if style <= 2:
        # A photographed flat field or gentle color ramp, optionally adjacent to
        # real detail. Draw the palette exclusively from the current training crop.
        v = h[:,:,rng.randint(edge),rng.randint(edge)][:,:,None,None]
        axis = torch.linspace(-1,1,edge,device='cuda')
        slope = torch.tensor(rng.uniform(-.08,.08,(1,3,2)),device='cuda',dtype=torch.float32)
        ramp = v + slope[:,:,0,None,None]*axis + slope[:,:,1,None,None]*axis[:,None]
        if style == 0: ramp = v.expand_as(h)
        if style == 2:
            cut = rng.randint(edge//3,edge*3//4)
            ramp[:,:,:,:cut] = h[:,:,:,:cut]
        h = ramp
    else:
        # Magnified photographic content covers defocus, sky and soft silhouettes.
        side = rng.randint(9, max(10,edge//2))
        y,x = rng.randint(edge-side+1,size=2)
        h = F.interpolate(h[:,:,y:y+side,x:x+side],size=(edge,edge),mode='bicubic',align_corners=False)
        if rng.rand()<.5: h=h*.58+.32
    if style>=5:
        levels=rng.randint(5,22)
        h=F.avg_pool2d(F.pad(hr[None].float()/255,(2,2,2,2),'reflect'),5,1)
        h=(h*levels).round()/levels
    h=(h.clamp(0,1)*255).round()/255
    ordinary=F.interpolate(h,scale_factor=.25,mode='bicubic',align_corners=False,antialias=True)
    return (ordinary[0].clamp(0,1)*255).round().byte(),(h[0]*255).round().byte()


def low_contrast_ordinary(hr,rng):
    """Rescale photographic texture around a sampled color, then bicubic-reduce."""
    h=hr[None].float()/255
    bic=lambda v:F.interpolate(v,scale_factor=.25,mode='bicubic',align_corners=False,antialias=True)
    b=bic(h)
    hi=b-F.avg_pool2d(F.pad(b,(1,1,1,1),'reflect'),3,1)
    requested=float(rng.uniform(.45,3.8))
    factor=(requested/(hi.square().mean().clamp_min(1e-8).sqrt()*255)).clamp(.015,1.4)
    palette=h[:,:,rng.randint(h.shape[2]),rng.randint(h.shape[3])][:,:,None,None]
    # Vary exposure and cast without introducing labeled or external images.
    mix=rng.uniform(0,.82)
    palette=(1-mix)*palette+mix*float(rng.choice([0.,1.]))
    x=palette+factor*(h-h.mean((2,3),keepdim=True))
    q=(x.clamp(0,1)*255).round()/255
    return (bic(q)[0].clamp(0,1)*255).round().byte(),(q[0]*255).round().byte()



def confidence(x,wide=False):
    mid=F.avg_pool2d(F.pad(x,(1,1,1,1),'reflect'),3,1)
    power=(x-mid).square().mean(1,keepdim=True)
    radius=20 if wide else 10
    power=F.avg_pool2d(F.pad(power,(radius,)*4,'replicate'),2*radius+1,1)
    a=((power.clamp_min(1e-12).sqrt()*255-(.52 if wide else .58))/(1.55 if wide else 1.8)).clamp(0,1)
    return a.square()*(3-2*a)



def batch(original,varied,targets,small_clean,rng,step):
    p = 48 if step<=3300 else (56 if step<=5000 else 64)
    # Six ordinary examples, five simulated, and one unpaired source example.
    xs, ys = [], []
    for i in range(12):
        if i==11:
            lr, latent = targets[rng.randint(len(targets))]
            y,x=(rng.randint(n-p+1) for n in lr.shape[1:])
            lr,latent=augment(lr[:,y:y+p,x:x+p],latent[:,y:y+p,x:x+p],rng)
            xs.append(lr)
            real_proxy=latent[None].float()/255
            continue
        if i==5 and rng.rand()<.45:
            h,lr=small_clean[rng.randint(len(small_clean))]
        else:
            pool=varied if rng.rand()<.38 else original
            h,b,d=pool[rng.randint(len(pool))]
            lr=b if i<6 else d
        y,x=(rng.randint(n-p+1) for n in lr.shape[1:])
        lr,h=augment(lr[:,y:y+p,x:x+p],h[:,4*y:4*(y+p),4*x:4*(x+p)],rng)
        if step>6800 and (i==2 and rng.rand()<.83):
            lr,h=low_contrast_ordinary(h,rng)
        if step>3300 and (i==4 or (i==3 and rng.rand()<.65)):
            lr,h=ordinary_background(h,rng,step>5000)
        xs.append(lr);ys.append(h)
    return (torch.stack(xs).float()/255).contiguous(memory_format=torch.channels_last),torch.stack(ys).float()/255,real_proxy


def train():
    torch.manual_seed(930)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    os.makedirs('submission',exist_ok=True)
    state=torch.load(CHECKPOINT,map_location='cpu',weights_only=True) if os.path.isfile(CHECKPOINT) else None
    start=state['step'] if state else 0
    if start>=STAGES[-1]:
        print('Final stage already complete');return
    stop=next(s for s in STAGES if s>start)
    net=R.load().to(memory_format=torch.channels_last)
    teacher=R.load().to(memory_format=torch.channels_last)
    net.requires_grad_(True)
    head=torch.nn.Conv2d(64,1,1).cuda()
    opt=torch.optim.Adam([{'params':net.parameters()},{'params':head.parameters()}],lr=1.e-4)
    if state:
        net.load_state_dict(state['net'])
        head.load_state_dict(state['head'])
        if start!=6800: opt.load_state_dict(state['optimizer'])
        del state
    if start==5000:
        R.save(net,'work/step5000.pt')
    anchors={}
    if start>=6800:
        # The blended checkpoint has already been evaluated as a usable network.
        guard=torch.load('work/guard.pt',map_location='cuda',weights_only=True)
        if start==6800: net.load_state_dict(guard)
        for name,p in net.named_parameters():
            v=guard[name]
            anchors[name]=v.mean((2,3),keepdim=True) if p.ndim==4 else v.clone()
        del guard
    replay=[]
    average=None
    samples=0
    original,varied=make_pairs(31+start)
    targets,small_clean=real_pairs()
    rng=np.random.RandomState(97+start)
    acts=[]
    hook=net.model[1].register_forward_hook(lambda m,x,y:acts.append(y))
    flag=(torch.arange(12,device='cuda')>=6).float()[:,None,None,None]
    w=torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    lum=lambda t:(t*w).sum(1,keepdim=True)
    crop=lambda t:t[:,:,16:-16,16:-16]
    rms=lambda t:(t.square().mean((1,2,3))+2e-7).sqrt()
    mae=lambda t:t.abs().mean((1,2,3))
    scaler=torch.amp.GradScaler('cuda',init_scale=256.,growth_interval=400,enabled=start>=3300)
    clock=time.monotonic()
    for step in range(start+1,stop+1):
        rate=np.interp(step,[1,300,1600,3300,5000,6800],[.00012,.00009,.000065,.000045,.00003,.000012])
        if step>6800: rate=np.interp(step,[6801,8600],[.000028,.000012])
        for group,mul in zip(opt.param_groups,(1,4)): group['lr']=float(rate*mul)
        X,Y,proxy=batch(original,varied,targets,small_clean,rng,step)
        late=step>5000
        if late and replay and rng.rand()<.52:
            prev_x,prev_y=replay.pop(rng.randint(len(replay)))
            X[0].copy_(prev_x);Y[0].copy_(prev_y)
        protected = step > 3300
        if protected:
            evidence=confidence(X[6:],late)
            # Where the origin is ambiguous, preserve the input's local tone.
            ordinary_tone=F.avg_pool2d(Y[6:],4,4)
            if late:
                source_hr=Y[6:].clone()
                paired_lr=F.interpolate(source_hr,scale_factor=.25,mode='bicubic',align_corners=False,antialias=True)
                paired_lr=(paired_lr.clamp(0,1)*255).round()/255
            correction=(1-evidence[:5])*(X[6:11]-ordinary_tone)
            Y[6:]=Y[6:]+F.interpolate(correction,scale_factor=4,mode='bilinear',align_corners=False)
            proxy=torch.lerp(X[11:],proxy,evidence[5:])
        acts.clear()
        # FP16 inference keeps the frozen teacher accurate on nearly flat inputs.
        with torch.autocast('cuda',dtype=torch.float16):
            teacher_inputs=[X[:6],proxy,paired_lr] if late else [X[:6],proxy]
            target_out=teacher(torch.cat(teacher_inputs).contiguous(memory_format=torch.channels_last)).float()
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.float16 if protected else torch.bfloat16):
            pred=net(X).float()
            logits=F.avg_pool2d(head(acts[0]),12,12).float()
            goal=flag.expand_as(logits)
            if protected:
                goal=torch.cat([torch.zeros_like(logits[:6]),F.avg_pool2d(evidence,12,12)])
            domain=F.binary_cross_entropy_with_logits(logits,goal)
            orig_err=crop(target_out[:6]-Y[:6])
            anchor=crop(pred[:6]-target_out[:6])
            clean_hr=crop(pred[:6]-Y[:6])
            # A fixed DN error costs much more PSNR on an easy photograph.
            weight=.038/rms(lum(orig_err)).clamp(.003 if protected else .006,.10)
            clean_loss=(weight*(.48*rms(lum(anchor))+.28*mae(anchor)+.12*mae(clean_hr)+.12*rms(lum(clean_hr)))).mean()
            err=crop(pred[6:11]-Y[6:])
            src_loss=(.34*mae(err)+.23*mae(lum(err))+.43*rms(lum(err))).mean()
            if late:
                difficulty=rms(lum(crop(target_out[7:]-source_hr))).detach().clamp(.016,.09)
                sw=.25+.75*.041/difficulty
                color=rms(F.avg_pool2d(lum(err),8,4))
                src_loss=(sw*(.32*mae(err)+.20*mae(lum(err))+.28*rms(lum(err))+.20*color)).mean()
            low=F.avg_pool2d(crop(pred[11:]-target_out[6:7]),8,4)
            real_loss=.6*mae(low).mean()+.4*rms(lum(low)).mean()
            if protected:
                loss=.55*clean_loss+.38*src_loss+.07*real_loss+.004*domain
            else:
                loss=.49*clean_loss+.43*src_loss+.08*real_loss+.004*domain
            if step>6800: loss=.52*clean_loss+.41*src_loss+.07*real_loss+.004*domain
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
        scaler.step(opt);scaler.update()
        if anchors and (step%8==0 or step==stop):
            # Keep the response to uniform fields near the validated network.
            for name,p in net.named_parameters():
                dc=p.data.mean((2,3),keepdim=True) if p.ndim==4 else p.data
                p.data.add_(anchors[name]-dc,alpha=.30)
        if late:
            risk=rms(lum(anchor.detach()))/rms(lum(orig_err)).clamp_min(.003)
            index=int(risk.argmax())
            if float(risk[index])>.33:
                replay.append((X[index].half().clone(),Y[index].half().clone()))
                if len(replay)>96: replay.pop(0)
            if step>=stop-360 and (stop-step)%40==0:
                samples+=1
                if average is None:
                    average={n:p.detach().clone() for n,p in net.named_parameters()}
                else:
                    for n,p in net.named_parameters(): average[n].lerp_(p.detach(),1/samples)
        if step%200==0 or step==stop:
            print(step,'clean/src/real/class',[round(float(t),4) for t in (clean_loss,src_loss,real_loss,domain)],'s',round(time.monotonic()-clock,1),flush=True)
        if step<=6800 and (step%400==0 or step==stop):
            R.save(net,OUTPUT)
    hook.remove()
    if stop < STAGES[-1]:
        torch.save(dict(net=net.state_dict(),head=head.state_dict(),optimizer=opt.state_dict(),step=stop),CHECKPOINT)
    if average is not None:
        for n,p in net.named_parameters():
            p.data.copy_(average[n])
        reference_path='work/step5000.pt' if stop==6800 else 'work/guard.pt'
        reference=torch.load(reference_path,map_location='cuda',weights_only=True)
        for n,p in net.named_parameters():
            p.data.lerp_(reference[n],.35)
        R.save(net,OUTPUT)
        if stop==6800:
            R.save(net,'work/step5000.pt')
            os.replace('work/step5000.pt','work/guard.pt')
    if stop==STAGES[-1]:
        torch.save(dict(step=stop),CHECKPOINT)
        os.remove('work/guard.pt')
    print('Saved',stop,flush=True)


if __name__=='__main__': train()
