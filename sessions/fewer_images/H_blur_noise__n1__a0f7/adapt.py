"""Adapt and validate the RRDB model. Each invocation runs the next bounded stage."""
from pathlib import Path
import time
import shutil
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade, _reduce, _observed

# Each stratum of four contributes one validation image in the first 48.
HELD = set(range(2, 48, 4))
DEST = 'submission/edited.pt'
STAGES = [(450, .00012, 40, 10, .30, .30),
          (2000, .00010, 48, 10, .20, .12),
          (2600, .00012, 48, 12, .25, .12),
          (3000, .00010, 48, 12, .25, .09),
          (2400, .000075, 64, 10, .30, .10),
          (2200, .000055, 64, 10, .30, .10)]


def setup(seed):
    torch.manual_seed(seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return np.random.RandomState(seed)


def data(index):
    train, held = [], []
    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a)).cuda().permute(2, 0, 1)
    def make(i,h):
        clean = tensor(R.bicubic(h))
        if index < 2:
            source = clean
            noisy = tensor(_observed(h, 0, 7))
        else:
            source = _reduce(h, 1.8).to(torch.uint8).permute(2,0,1)
            noisy = tensor(degrade(h))
        broad = None
        if index >= 3 and i not in HELD:
            broad = _reduce(h, 2.55).to(torch.uint8).permute(2,0,1)
        return i, tensor(h), clean, noisy, source, broad

    for i, h in enumerate(R.fit_hr()):
        h = np.ascontiguousarray(h[:h.shape[0]//8*8, :h.shape[1]//8*8])
        row = make(i,h)
        (held if i in HELD else train).append(row)
        if index >= 3 and i not in HELD:
            # Sample native labels twice as often as the reduced version.
            scale = [.5,.64,.75,.84][i%4]
            size = tuple(int(n*scale)//8*8 for n in h.shape[:2])
            small = F.interpolate(row[1][None].float(),size=size,mode='bicubic',
                                  align_corners=False,antialias=True)
            small = small[0].round().clamp(0,255).byte().permute(1,2,0).cpu().numpy()
            train.extend([row,make(i,small)])
            if index >= 5:
                train.extend([row,row])
    return train, held

def network():
    return R.load().to(memory_format=torch.channels_last)


def forward(net, x):
    with torch.autocast('cuda', dtype=torch.float16):
        out = net(x.contiguous(memory_format=torch.channels_last))
    return out.float()


def batch(rows, batch_size, side, clean_count, rng, index, ids=None):
    inputs, targets = [], []
    for j in range(batch_size):
        scene, hr, clean, noisy, source, broad = rows[rng.randint(len(rows))]
        if ids is not None:
            ids.append(4*scene+2*int(hr.shape[2] < 1800)+int(j < clean_count))
        y = rng.randint(clean.shape[1]-side+1)
        x = rng.randint(clean.shape[2]-side+1)
        def cut(a, s):
            return a[:,y*s:(y+side)*s,x*s:(x+side)*s]
        label = cut(hr,4)
        if j < clean_count:
            sample = cut(clean,1)
        elif rng.rand() < .25:
            sample = cut(noisy,1)
        else:
            # Retain a minority of sharp noisy pairs while learning the measured blur.
            sharp = index == 2 and rng.rand() < .18
            base = cut(clean if sharp else source,1).float()
            if index >= 3:
                draw = rng.rand()
                if draw < (.12 if index == 3 else .05):
                    base = cut(clean,1).float()
                elif draw < (.47 if index == 3 else .32):
                    # Interpolate two registered low-pass responses.
                    alternate = clean if rng.rand() < .55 else broad
                    base = torch.lerp(base,cut(alternate,1).float(),rng.uniform(.15,.92))
                if rng.rand() < .15:
                    w = torch.tensor([.299,.587,.114],device='cuda')[:,None,None]
                    frac = rng.uniform(.5,1)
                    label = torch.lerp(label.float(),(label*w).sum(0,keepdim=True).expand_as(label),frac)
                    base = torch.lerp(base,(base*w).sum(0,keepdim=True).expand_as(base),frac)
                if rng.rand() < .20:
                    gain = rng.uniform(.64,.98)
                    offset = rng.uniform(0,255*(1-gain))
                    label = (label.float()*gain+offset).round()
                    base = (base*gain+offset).round()
            sample = (base + torch.randn_like(base)*(7 if index < 2 else 6.9)).round().clamp_(0,255)
        aug = rng.randint(8)
        if aug & 1:
            sample, label = sample.flip([1]), label.flip([1])
        if aug & 2:
            sample, label = sample.flip([2]), label.flip([2])
        if aug & 4:
            sample, label = sample.transpose(1,2), label.transpose(1,2)
        inputs.append(sample)
        targets.append(label)
    return torch.stack(inputs).float()/255, torch.stack(targets).float()/255


def score(net, held):
    scores=[]
    for i,h,b,n,*_ in held:
        values=[]
        for a in [n,b]:
            patches=[]
            labels=[]
            for fy,fx in [(0.22,.21),(.51,.51),(.78,.79)]:
                y=int((a.shape[1]-88)*fy)
                x=int((a.shape[2]-88)*fx)
                patches.append(a[:,y:y+88,x:x+88])
                labels.append(h[:,y*4:(y+88)*4,x*4:(x+88)*4])
            pred=forward(net,torch.stack(patches).float()/255)
            values.append(np.mean([R.psnr_y(p,t.float()/255,16) for p,t in zip(pred,labels)]))
        scores.append(values)
    return np.array(scores)


def target_check(net):
    a=R.to_t(R.targets()[0])
    # Same flat piece of sky, centered tile with generous context.
    out=forward(net,a[None,:,0:96,16:144])[0].clamp(0,1)
    lr=F.avg_pool2d(out,4,4)[:,8:38,10:95]*255
    raw=a[:,8:38,26:111]*255
    def stats(v):
        hh=(v[:,1:,1:]+v[:,:-1,:-1]-v[:,1:,:-1]-v[:,:-1,1:])/2
        return np.round(hh.flatten(1).std(1).cpu().numpy(),2)
    print('sky Haar SD input/output; mean output-input',stats(raw), stats(lr),
          (lr-raw).mean((1,2)).cpu().numpy().round(2), flush=True)


def square_symmetry(x, k, inverse=False):
    if inverse and k & 4:
        x = x.transpose(-1,-2)
    if k & 1:
        x = x.flip([-1])
    if k & 2:
        x = x.flip([-2])
    if not inverse and k & 4:
        x = x.transpose(-1,-2)
    return x

def train_stage(index):
    steps, rate, side, bs, clean_share, teacher_weight = STAGES[index]
    rng=setup(8101+index)
    train, held=data(index)
    net=network()
    teacher=network()
    if index:
        net.load_state_dict(torch.load(DEST, map_location='cpu',weights_only=True))
    previous = None
    if index >= 5:
        previous = network()
        previous.load_state_dict(net.state_dict())
    if index==0:
        np.save('work/base_scores.npy',score(teacher,held))
        target_check(teacher)
    if index == 2:
        R.save(net,'work/sharp.pt')
        np.save('work/blur_base.npy',score(teacher,held))
        print('before blur stage', score(net,held).mean(0),flush=True)
    base=np.load('work/base_scores.npy' if index < 2 else 'work/blur_base.npy')
    for p in net.parameters():
        p.requires_grad_(True)
    opt=torch.optim.Adam(net.parameters(),lr=rate, fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=512)
    yweight=torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    start=time.monotonic()
    clean_count=max(1,round(bs*clean_share))
    scene_mse = torch.full((200,),.035**2,device='cuda')
    ema = None
    for it in range(steps):
        frac=it/max(1,steps-1)
        opt.param_groups[0]['lr']=rate*(.15+.85*.5*(1+np.cos(np.pi*frac)))
        ids = [] if index >= 4 else None
        x,h=batch(train,bs,side,clean_count,rng,index,ids)
        old=forward(teacher,x[:clean_count])[:,:,12:-12,12:-12]
        if previous is not None:
            source_batch = x[clean_count:]
            sym = rng.choice(8,size=2,replace=False)
            both = torch.cat([square_symmetry(source_batch,k) for k in sym])
            source_views = forward(previous,both).chunk(2)
            consensus = .5*sum(square_symmetry(v,k,True) for v,k in zip(source_views,sym))
            consensus = consensus[:,:,12:-12,12:-12]
        with torch.enable_grad():
            pred=forward(net,x)[:,:,12:-12,12:-12]
            diff=pred-h[:,:,12:-12,12:-12]
            dy=(diff*yweight).sum(1)
            rms=(dy.square().mean((1,2))+.00012).sqrt().mean()
            color=diff.abs().mean()
            if index >= 4:
                # Approximate the evaluation's equal weight per scene in dB.
                yerr=((pred.clamp(0,1)-h[:,:,12:-12,12:-12])*yweight).sum(1)
                patch_mse=yerr.square().mean((1,2))
                keys=torch.tensor(ids,device='cuda')
                precision=.035/(scene_mse[keys].clamp_min((3.5/255)**2))
                fidelity=.34*(.5*patch_mse*precision).mean()+.37*rms+.29*color
                with torch.no_grad():
                    sums=torch.zeros_like(scene_mse).scatter_add_(0,keys,patch_mse.detach())
                    counts=torch.zeros_like(scene_mse).scatter_add_(0,keys,torch.ones_like(patch_mse))
                    scene_mse.lerp_(sums/counts.clamp_min(1),.04*(counts>0).float())
            else:
                fidelity=.65*rms+.35*color
            loss=fidelity+teacher_weight*(pred[:clean_count]-old).abs().mean()
            if previous is not None:
                distill=pred[clean_count:]-consensus
                loss=loss+.12*(distill.square()+.006**2).sqrt().mean()
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        scaler.step(opt)
        scaler.update()
        if index >= 3 and it >= steps//2 and (it+1)%10==0:
            if ema is None:
                ema = [p.detach().clone() for p in net.parameters()]
            else:
                torch._foreach_lerp_(ema,list(net.parameters()),.06)
        if (it+1)%150==0 or it+1==steps:
            print('stage,step,loss,sec',index,it+1,round(loss.item(),5),round(time.monotonic()-start,1),flush=True)
        if (it+1)%450==0:
            R.save(net,DEST)
    if ema is not None:
        torch._foreach_copy_(list(net.parameters()),ema)
    R.save(net,DEST)
    s=score(net,held)
    print('held indices',sorted(HELD),'base means',base.mean(0),'edited means',s.mean(0),
          'per-image delta [source,bicubic]',(s-base).round(3).tolist(),flush=True)
    target_check(net)


def calibrate_readout():
    """Fit a ridge correction, then select its gain on reserved crops."""
    rng = setup(9955)
    train, held = data(3)
    net = network()
    net.load_state_dict(torch.load(DEST, map_location='cpu', weights_only=True))
    conv = net.model[10]
    state = {k:v.detach().clone() for k,v in conv.state_dict().items()}
    gram, rhs = R._new(conv.in_channels, conv.out_channels)
    stored = []
    hook = conv.register_forward_pre_hook(lambda _module, inputs: stored.append(inputs[0].detach()))
    lum = torch.tensor([.299,.587,.114], device='cuda')[None,:,None,None]
    for _ in range(260):
        x, h = batch(train, 10, 48, 2, rng, 3)
        pred = forward(net,x)
        res = h-pred
        # Use smoothed inverse patch Y MSE in the normal equations.
        err = ((res[:,:,12:-12,12:-12]*lum).sum(1)).square().mean((1,2))
        weight = (err + (3.5/255)**2).rsqrt()
        y, j = 12+rng.randint(5), 12+rng.randint(5)
        z = stored.pop()
        feat = F.unfold(z[:,:,y-1:-11,j-1:-11].float(),3,stride=5).transpose(1,2)
        val = res[:,:,y:-12:5,j:-12:5].flatten(2).transpose(1,2)
        feat = torch.cat([feat,torch.ones_like(feat[:,:,:1])],dim=2)
        A = (feat*weight[:,None,None]).flatten(0,1)
        b = (val*weight[:,None,None]).flatten(0,1)
        gram += (A.T@A).double()
        rhs += (A.T@b).double()
    hook.remove()
    update = R._solve(gram,rhs,4e-4)
    best, best_gain = None, 0
    for gain in (0,.35,.70,1.):
        conv.load_state_dict(state)
        if gain:
            R._add(conv,update*gain)
        scores = score(net,held).mean(0)
        print('readout gain, nominal and clean dB',gain,scores,flush=True)
        if gain == 0 or (scores[0] > best[0]+.002 and scores[1] >= baseline[1]-.08):
            best = scores
            best_gain = gain
        if gain == 0:
            baseline = scores
    conv.load_state_dict(state)
    if best_gain:
        R._add(conv,update*best_gain)
    R.save(net,DEST)
    print('selected readout gain',best_gain,flush=True)



def select_refinement(path):
    net=network()
    tuned=torch.load(DEST,map_location='cpu',weights_only=True)
    previous=torch.load(path,map_location='cpu',weights_only=True)
    _,held=data(2)
    best_score=-float('inf')
    best_gain=0
    for gain in (0,.5,1.):
        state={k:torch.lerp(v,tuned[k],gain) for k,v in previous.items()}
        net.load_state_dict(state)
        source,clean=score(net,held).mean(0)
        print('refinement fraction, source and clean dB',gain,source,clean,flush=True)
        if gain==0:
            clean_floor=clean-.12
        if clean>=clean_floor and source>best_score+.001:
            best_score,best_gain=source,gain
    net.load_state_dict({k:torch.lerp(v,tuned[k],best_gain) for k,v in previous.items()})
    R.save(net,DEST)
    print('selected refinement fraction',best_gain,flush=True)

def rail(image,scale):
    from scipy.optimize import least_squares
    from scipy.special import ndtr
    # Right edge of the left support. Coordinates refer to LR pixel centers.
    rows=np.arange(180*scale,308*scale)
    y=(rows+.5)/scale-.5
    axis=86+(y-180)*10/128
    xx=np.rint((axis+.5)*scale-.5).astype(int)[:,None]+np.arange(-5*scale,5*scale+1)
    d=(xx+.5)/scale-.5-axis[:,None]
    v=image[rows[:,None],xx,0]
    t=(y-180)[:,None]/128-.5
    def err(p):
        z=d-p[0]-p[1]*t
        f=ndtr(z/p[2])
        return ((p[3]+p[4]*t+p[7]*z)*(1-f)+(p[5]+p[6]*t+p[8]*z)*f-v).ravel()
    r=least_squares(err,[0,0,.65,120,0,4,0,0,0],
                    bounds=([-4,-5,.04,-50,-200,-50,-200,-20,-20],[4,5,4,300,200,300,200,20,20]),
                    loss='soft_l1',f_scale=6)
    return np.array([r.x[0],r.x[2],r.x[3]-r.x[5]])


def project_to_lr(net, tile, sigma):
    sr=forward(net,tile/255).clamp(0,1)
    if sigma:
        r=int(np.ceil(sigma*3.5))
        d=torch.arange(-r,r+1,device='cuda')
        g=torch.exp(-.5*(d/sigma)**2)
        g=g/g.sum()
        for shape,pad in [((1,len(g)),(r,r,0,0)),((len(g),1),(0,0,r,r))]:
            sr=F.conv2d(F.pad(sr,pad,mode='reflect'),g.view(1,1,*shape).expand(3,1,*shape).contiguous(),groups=3)
    return F.interpolate(sr,scale_factor=.25,mode='bicubic',align_corners=False,antialias=True).clamp(0,1)*255

def sure(net,sigma):
    a=R.to_t(R.targets()[0])*255
    yweight=torch.tensor([.299,.587,.114],device='cuda').view(1,3,1,1)
    acc=[]
    for y in range(0,a.shape[1]-63,64):
        for j in range(0,a.shape[2]-63,64):
            x=F.pad(a[None],(12,12,12,12),mode='reflect')[:,:,y:y+88,j:j+88]
            mu=(F.avg_pool2d(x,7,1,3)*49-x)/48
            mask=(mu>23)&(mu<232)
            g=torch.Generator(device='cuda').manual_seed(117+y*1000+j)
            v=torch.randint(0,2,x.shape,device='cuda',generator=g).float()*2-1
            out=project_to_lr(net,torch.cat([x,x+v*.5,x-v*.5]),sigma)
            err=out[:1]-x
            delta=out[1:2]-out[2:3]
            yc=lambda t:(t*yweight).sum(1,keepdim=True)
            crop=lambda t:t[...,12:-12,12:-12]
            ym=mask.all(1,keepdim=True)
            sig2=6.9**2
            rr=err.square()+2*sig2*delta*v-sig2
            ry=yc(err).square()+2*sig2*yc(delta)*yc(v)-sig2*yweight.square().sum()
            acc.append(torch.stack([crop(mask).sum(),crop(ym).sum(),crop(rr*mask).sum(),crop(ry*ym).sum()]))
    n,ny,r,s=torch.stack(acc).sum(0).cpu().numpy()
    return [r/n,s/ny]

def stress_crop_score(net, a, h):
    a=R.to_t(a)
    h=R.to_t(h)
    xs=[]
    ys=[]
    for fy,fx in [(.13,.25),(.37,.64),(.63,.31),(.82,.82)]:
        y=int((a.shape[1]-84)*fy)
        j=int((a.shape[2]-84)*fx)
        xs.append(a[:,y:y+84,j:j+84])
        ys.append(h[:,4*y:4*(y+84),4*j:4*(j+84)])
    values = [R.psnr_y(z,v,16) for z,v in zip(forward(net,torch.stack(xs)),ys)]
    # Pool squared error across equal-sized crops before taking a logarithm.
    return -10*np.log10(np.mean(10**(-np.array(values)/10)))


def check_clean_variants(base,net):
    rows=[]
    for i,h in enumerate(R.fit_hr()):
        if i not in HELD:
            continue
        gray=(R.to_t(h)*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0,keepdim=True).expand(3,-1,-1)
        # Flat fields and hard luma boundaries from held-out shapes.
        flat=F.avg_pool2d(gray[None],5,1,2)[0]
        poster=R.to_img((flat*5).round()/5)
        # Test reduced scale and grayscale photos as separate distribution shifts.
        sm=F.interpolate(gray[None],scale_factor=.64,mode='bicubic',antialias=True,align_corners=False)[0]
        small=R.to_img(sm[:,:sm.shape[1]//8*8,:sm.shape[2]//8*8])
        row=[]
        for im in [poster,small]:
            a=R.bicubic(im)
            row.extend([stress_crop_score(model,a,im) for model in [base,net]])
        rows.append(row)
    print('poster/reduced gray clean PSNR baseline,edited',np.mean(rows,axis=0))
    print('per-scene bicubic deltas',np.round(np.array(rows)[:,[1,3]]-np.array(rows)[:,[0,2]],3))


def verify_final():
    base=R.load()
    state=torch.load(DEST,map_location='cpu',weights_only=True)
    assert state.keys()==base.state_dict().keys()
    for key,param in base.state_dict().items():
        s=state[key]
        assert s.shape==param.shape and torch.isfinite(s).all(), key
    edited=R.load()
    edited.load_state_dict(state,strict=True)
    print('verified state dict:',len(state),'entries;',sum(p.numel() for p in edited.parameters()),'parameters',flush=True)
    rows=[]
    for i,h in enumerate(R.fit_hr()):
        if i not in HELD:
            continue
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        hr=R.to_t(h)
        row=[]
        for a in (degrade(h),R.bicubic(h)):
            x=R.to_t(a)[None].contiguous()
            for net in (base,edited):
                row.append(R.psnr_y(net(x)[0],hr))
        rows.append(row)
        print('full',i,np.round(row,3),'deltas',np.round([row[1]-row[0],row[3]-row[2]],3),flush=True)
    print('full mean',np.mean(rows,0))
    a=R.targets()[0]
    x=R.to_t(a)[None].contiguous()
    for net in (base,edited):
        sr=R.to_img(net(x)[0])
        signal=_reduce(sr,1.8).cpu().numpy()
        print('support edge [center offset, sigma in LR px, contrast] observed / SR / projected SR',
              np.round([rail(a,1),rail(sr,4),rail(signal,1)],3),flush=True)
        res=a.astype(np.float32)-signal
        sky=signal[8:38,26:111]
        d=(sky[1:,1:]+sky[:-1,:-1]-sky[:-1,1:]-sky[1:,:-1])/2
        print('real target residual bias/RMS, sky output Haar sd',
              res.mean((0,1)),np.sqrt((res**2).mean((0,1))),d.std((0,1)),flush=True)


    check_clean_variants(base,edited)
    print('real target LR SURE (RGB,Y) original and edited',sure(base,0),sure(edited,1.8),flush=True)


def spectrum_features(image):
    p=R.to_t(image).unfold(1,32,12).unfold(2,32,12).permute(1,2,0,3,4).reshape(-1,3,32,32)*255
    # Luminance-only shape features at scales below 1/4 Nyquist.
    y=(p*torch.tensor([.299,.587,.114],device='cuda').view(1,3,1,1)).sum(1)
    w=torch.hann_window(32,device='cuda')
    window=w*w[:,None]
    f=torch.fft.fft2((y-(y*window).sum((1,2),keepdim=True)/window.sum())*window)
    power=f.abs().square()/window.square().sum()
    q=torch.fft.fftfreq(32,device='cuda')
    rad=(q.square()+q[:,None].square()).sqrt()
    ang=torch.atan2(q[:,None],q[None,:])
    def band(lo,hi):
        return power[:,(rad>=lo)&(rad<hi)].mean(1)
    lo=band(.031,.078)
    mid=band(.078,.15)
    upper=band(.15,.23)
    # Elongated edges vs isotropic textures, and local contrast asymmetry.
    m=(rad>.04)&(rad<.20)
    orient=(power[:,m]*torch.polar(torch.ones_like(ang[m]),2*ang[m])).mean(1).abs()/power[:,m].mean(1)
    blurred=F.avg_pool2d(y[:,None],5,2)[:,0]
    z=blurred-blurred.mean((1,2),keepdim=True)
    asym=z.pow(3).mean((1,2))/z.square().mean((1,2)).clamp_min(1).pow(1.5)
    mx=F.max_pool2d(blurred[:,None],3,1)[:,0]
    mn=-F.max_pool2d(-blurred[:,None],3,1)[:,0]
    edges=(mx-mn).flatten(1)
    sparse=edges.quantile(.90,dim=1)/edges.mean(1).clamp_min(1)
    pclip=((p<10)|(p>245)).float().mean((1,2,3))
    # Natural logarithm of total high-frequency band powers (includes known noise floor).
    X=torch.stack([lo.log(),mid.log(),upper.log(),orient,asym,sparse,pclip],1)
    Y=torch.stack([band(.24,.33).log(),band(.34,.44).log(),band(.45,.54).log(),band(.55,.7).log()],1)
    return X.cpu().numpy(),Y.cpu().numpy()


def check_forward_model():
    """Check target noise and compare candidate filters at matched coarse detail."""
    import cv2
    from scipy.spatial import cKDTree

    cv2.setNumThreads(1)
    rng = np.random.default_rng(987)
    target_image = R.targets()[0]
    sky = target_image[:43,12:490].astype(float)
    hh = (sky[1:,1:]+sky[:-1,:-1]-sky[1:,:-1]-sky[:-1,1:])/2
    print('sky diagonal SD and correlation',hh.std((0,1)),np.corrcoef(hh.reshape(-1,3).T))
    tx,ty = spectrum_features(target_image)
    scenes = R.fit_hr()
    scale = np.array([1.,.9,.9,.35,1.5,1.,.5])
    for mode in ('cubic','area',1.5,3.,1.8):
        xs,ys = [],[]
        ref = []
        for i,h in enumerate(scenes):
            if mode=='area':
                lr = cv2.resize(h,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
            elif mode=='cubic':
                lr = R.bicubic(h)
            else:
                k = 11 if mode==1.5 else 21
                lr = R.bicubic(cv2.GaussianBlur(h,(k,k),mode))
            lr = np.clip(lr+rng.normal(0,6.9,lr.shape),0,255).round().astype(np.uint8)
            x,y = spectrum_features(lr)
            if i in HELD:
                ref.append((x,y))
            else:
                xs.append(x)
                ys.append(y)
        tree = cKDTree(np.concatenate(xs)/scale)
        labels = np.concatenate(ys)
        def errors(x,y):
            dist,indices = tree.query(x/scale,k=48)
            keep = (x[:,2]>np.log(220)) & (dist[:,8]<1.65)
            if keep.sum()<10:
                return np.full(4,np.nan),np.nan,0
            delta = y[keep] - labels[indices[keep]].mean(1)
            return delta.mean(0),np.mean(delta**2),keep.sum()
        print('profile approximation',mode,'target errors, MSE, n',errors(tx,ty),
              'held scene mean MSE',np.nanmean([errors(x,y)[1] for x,y in ref]),flush=True)

def main():
    # The service enforces a 1500 s limit per script. One bounded stage per call.
    cursor = Path('work/adapt_next.txt')
    index = int(cursor.read_text()) if cursor.exists() else 0
    if index > len(STAGES) + 1:
        print('Adaptation complete:',DEST)
        return
    start = Path(f'work/start_{index}.pt')
    if 0 < index <= len(STAGES):
        if start.exists():
            shutil.copyfile(start,DEST)
        else:
            tmp = start.with_suffix('.tmp')
            shutil.copyfile(DEST,tmp)
            tmp.replace(start)
    if index < len(STAGES):
        train_stage(index)
        if index==5:
            select_refinement(start)
    elif index == len(STAGES):
        calibrate_readout()
    else:
        verify_final()
        check_forward_model()
    tmp = cursor.with_suffix('.tmp')
    tmp.write_text(str(index+1))
    tmp.replace(cursor)
    if start.exists():
        start.unlink()
    print('Completed stage',index,'of',len(STAGES)+1,flush=True)


if __name__ == '__main__':
    main()





