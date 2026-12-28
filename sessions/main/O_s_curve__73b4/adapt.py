"""Reproduce the source-specific edit. Run this script in successive GPU jobs.
The small stage marker allows each job to finish within the per-job time limit.
See program.md for the input files, stage order, split and validation results.
"""
import numpy as np
import torch
import resolve as R


def make_checks(degrade):
    pairs = []
    for i, image in enumerate(R.fit_hr()[40:]):
        # Sample three separate regions of each scene, including off-centre content.
        for a, b in [(.5,.5), (.15,.8), (.85,.2)]:
            y = int(a * (image.shape[0]-480)) // 8 * 8
            x = int(b * (image.shape[1]-480)) // 8 * 8
            h = image[y:y+480, x:x+480].copy()
            pairs.append((R.to_t(h), R.to_t(degrade(h)), R.to_t(R.bicubic(h))))
    return pairs


def scores(net, checks):
    out = []
    for h, s, b in checks:
        with torch.no_grad():
            pred = net(torch.stack([s,b]))
        out.append([R.psnr_y(p,h,24) for p in pred])
    return np.array(out).reshape(-1,3,2).mean(1)



import time
from pathlib import Path

import cv2
import torch.nn.functional as F
import degrade as pipeline


def as_bytes(image):
    return torch.from_numpy(np.ascontiguousarray(image)).permute(2,0,1).to("cuda")


def make_pairs(seed):
    rng=np.random.RandomState(seed)
    pairs=[]
    for image_index,raw in enumerate(R.fit_hr(40)):
        h=np.ascontiguousarray(raw[:raw.shape[0]//8*8,:raw.shape[1]//8*8])
        # Make additional ordinary and source pairs with the same exposure and colour jitter.
        gamma=rng.uniform(.68,1.52)
        gain=rng.uniform(.88,1.12,size=(1,1,3)).astype(np.float32)
        extra=np.rint(255*np.clip((h.astype(np.float32)/255)**gamma*gain,0,1)).astype(np.uint8)
        for hr in [h,extra]:
            if hr is extra and image_index%2==0:
                # Bracket the spatial uncertainty with the closest positive Gaussian PSF.
                blurred=cv2.GaussianBlur(hr.astype(np.float32),(17,17),2.25,borderType=cv2.BORDER_REFLECT)
                x=cv2.resize(blurred,None,fx=.25,fy=.25,interpolation=cv2.INTER_LINEAR)/255
                x=np.clip(x,0,1)
                a=x**pipeline.STRENGTH
                source_lr=np.rint(255*a/(a+(1-x)**pipeline.STRENGTH)).astype(np.uint8)
            else:
                source_lr=pipeline.degrade(hr)
            pairs.append((as_bytes(hr),as_bytes(source_lr),as_bytes(R.bicubic(hr))))
    return pairs


def orient(x,code):
    if code & 1:
        x=x.flip([1])
    if code & 2:
        x=x.flip([2])
    if code & 4:
        x=x.transpose(1,2)
    return x


def pack(tensors):
    return torch.stack(tensors).to(dtype=torch.float32,memory_format=torch.channels_last).div_(255)


def training_batch(pairs,real,rng,ordinary,source,unpaired,side):
    xs,ys=[],[]
    for j in range(ordinary+source+unpaired):
        if j<ordinary+source:
            h,s,b=pairs[rng.randint(len(pairs))]
            lr=b if j<ordinary else s
        else:
            lr=real[rng.randint(len(real))]
        y=rng.randint(lr.shape[1]-side+1)
        x=rng.randint(lr.shape[2]-side+1)
        code=rng.randint(8)
        xs.append(orient(lr[:,y:y+side,x:x+side],code))
        if j<ordinary+source:
            ys.append(orient(h[:,4*y:4*(y+side),4*x:4*(x+side)],code))
    return pack(xs),pack(ys)


def render(sr):
    # Differentiable interior of the same pipeline for unpaired LR consistency.
    x=F.interpolate(sr.float().clamp(0,1),scale_factor=.25,mode='bicubic',antialias=True,align_corners=False)
    t=torch.arange(-2,3,device=x.device,dtype=x.dtype)
    k=(-.5*(t/.55).square()).exp()
    k=k/k.sum()
    k=(k[:,None]*k[None,:]).expand(3,1,5,5).contiguous()
    x=F.conv2d(x,k,padding=2,groups=3).clamp(0,1)
    if pipeline.CURVE=='logistic':
        a=x.pow(pipeline.STRENGTH)
        return a/(a+(1-x).pow(pipeline.STRENGTH))
    return x+pipeline.STRENGTH*(x*x*(3-2*x)-x)


def supervised(pred,gt,teacher,ordinary,anchor):
    p=pred[:len(gt),:,16:-16,16:-16].float()
    y=gt[:,:,16:-16,16:-16]
    ref=teacher[:,:,16:-16,16:-16].float()
    w=y.new_tensor([.299,.587,.114])[None,:,None,None]
    d=p-y
    lumin=(d*w).sum(1)
    rmse=(lumin.square().mean((1,2))+1.e-6).sqrt()
    recon=.45*d.abs().mean((1,2,3))+.55*rmse
    ref_error=((ref-y[:ordinary])*w).sum(1).square().mean((1,2))
    scale=(.035/(ref_error+.00008).sqrt()).clamp(.35,3.5)
    drift=(p[:ordinary]-ref).abs().mean((1,2,3))
    return recon[ordinary:].mean()+((.60*recon[:ordinary]+anchor*drift)*scale).mean()


def select_checkpoint(model,reference,checks,base,best,step):
    saved=None
    candidates=[1.,.94,.85,.73,.60,.46,.32,.20,.10]
    for mix in candidates:
        if mix<1:
            if saved is None:
                saved=[p.detach().clone() for p in model.parameters()]
            for p,a,b in zip(model.parameters(),reference.parameters(),saved):
                p.copy_(torch.lerp(a,b,mix))
        gains=scores(model,checks)-base
        gain,ordinary=gains.mean(0)
        print('candidate',step,mix,'mean gains',np.round([gain,ordinary],3),'bicubic per scene',np.round(gains[:,1],2),flush=True)
        if ordinary>=-.70 and gains[:,1].min()>=-3.8:
            if gain>best:
                best=gain
                R.save(model,'submission/edited.pt')
                print('accepted',step,mix,'gain',round(best,3),flush=True)
            if mix<.95:
                break
    if saved is not None:
        for p,w in zip(model.parameters(),saved):
            p.copy_(w)
    return best


def make_guard_pairs(seed):
    """Ordinary bicubic inputs whose clean originals are smooth or graphic-like."""
    rng=np.random.RandomState(seed)
    result=[]
    for i,raw in enumerate(R.fit_hr(40)):
        # Use a different part of each training scene for every construction.
        for kind in range(5):
            side=min(896,raw.shape[0],raw.shape[1])//8*8
            y=rng.randint(raw.shape[0]-side+1);x=rng.randint(raw.shape[1]-side+1)
            h=raw[y:y+side,x:x+side].copy()
            if kind<2:
                # Smooth originals at many native resolutions, including soft gradients.
                factor=int(rng.choice([3,4,6,8,12,16,24,40])) if kind==0 else int(rng.choice([2,3,4,6]))
                small=cv2.resize(h,(side//factor,side//factor),interpolation=cv2.INTER_AREA)
                mode=int(rng.choice([cv2.INTER_LINEAR,cv2.INTER_CUBIC]))
                h=cv2.resize(small,(side,side),interpolation=mode)
            elif kind==2:
                small=cv2.resize(h,(side//5,side//5),interpolation=cv2.INTER_AREA)
                step=rng.randint(16,49)
                small=np.rint(np.rint(small.astype(float)/step)*step).clip(0,255).astype(np.uint8)
                mode=int(rng.choice([cv2.INTER_NEAREST,cv2.INTER_LINEAR]))
                h=cv2.resize(small,(side,side),interpolation=mode)
            elif kind==3:
                # Piecewise flat scenes and thin contours inherit colours/geometry from HR.
                small=cv2.resize(h,(side//2,side//2),interpolation=cv2.INTER_AREA)
                lum=cv2.cvtColor(small,cv2.COLOR_RGB2GRAY)
                edges=cv2.Canny(lum,35,105)>0
                palette=np.percentile(h.reshape(-1,3),[10,88],axis=0).astype(np.uint8)
                small=np.where(edges[:,:,None],palette[0],palette[1])
                h=cv2.resize(small,(side,side),interpolation=cv2.INTER_CUBIC)
            else:
                sigma=rng.uniform(1.2,4.8)
                h=cv2.GaussianBlur(h,(0,0),sigma)
            if (i+kind)%3==0:
                h=cv2.cvtColor(cv2.cvtColor(h,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
            if (i+kind)%4==0:
                u=h.astype(np.float32)/255
                a=u**1.55
                h=np.rint(255*a/(a+(1-u)**1.55)).astype(np.uint8)
            result.append((as_bytes(h),as_bytes(R.bicubic(h))))
    return result


def protected_batch(pairs,guards,real,rng,ordinary,source,unpaired,side):
    xs,ys=[],[]
    for j in range(ordinary+source+unpaired):
        if j<2:
            pool=guards[j] if isinstance(guards,tuple) else guards
            h,lr=pool[rng.randint(len(pool))]
        elif j<ordinary+source:
            h,s,b=pairs[rng.randint(len(pairs))]
            lr=b if j<ordinary else s
        else:
            lr=real[rng.randint(len(real))]
        y=rng.randint(lr.shape[1]-side+1)
        x=rng.randint(lr.shape[2]-side+1)
        code=rng.randint(8)
        xs.append(orient(lr[:,y:y+side,x:x+side],code))
        if j<ordinary+source:
            ys.append(orient(h[:,4*y:4*(y+side),4*x:4*(x+side)],code))
    return pack(xs),pack(ys)


def local_protection(pred,truth,original):
    # Score local ordinary drift relative to the teacher's local reconstruction error.
    w=pred.new_tensor([.299,.587,.114],dtype=torch.float32)[None,:,None,None]
    ref=original[:,:,24:-24,24:-24].float()
    y=truth[:len(ref),:,24:-24,24:-24]
    sr=pred[:len(ref),:,24:-24,24:-24].float()
    squared=lambda u: F.avg_pool2d((u*w).sum(1,keepdim=True).square(),32,24)
    ratio=((squared(sr-ref)+2.e-7)/(squared(ref-y)+.00004)).sqrt().flatten(1)
    hard=torch.topk(ratio,max(1,ratio.shape[1]//4),dim=1).values.mean()
    return .014*hard


def adapt_stage(stage,steps,rate,ordinary,source,unpaired,side,anchor):
    torch.manual_seed(1931+stage)
    rng=np.random.RandomState(1732+stage)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    pairs=make_pairs(879+stage)
    guards=make_guard_pairs(4332+stage)
    real=[as_bytes(img) for img in R.targets()[:16]]
    checks=make_checks(pipeline.degrade)
    ref=R.load().to(memory_format=torch.channels_last)
    model=R.load().to(memory_format=torch.channels_last)
    if stage:
        model.load_state_dict(torch.load('submission/edited.pt',map_location='cuda',weights_only=True))
    base=scores(ref,checks)
    initial=scores(model,checks)-base
    best=float(initial[:,0].mean()) if initial[:,1].mean()>=-.74 else -1.e9
    print('reference scene PSNR [source, ordinary]',np.round(base,3),'initial gains',initial.mean(0),flush=True)
    checkpoint_anchor=ref
    if stage==2:
        checkpoint_anchor=R.load().to(memory_format=torch.channels_last)
        checkpoint_anchor.load_state_dict(model.state_dict())
        model.load_state_dict(torch.load('work/last_raw.pt',map_location='cuda',weights_only=True))
        mined=build_hard_examples(model,ref,pairs,guards,side,20431)
        guards=(mined,guards)
    model.requires_grad_(True)
    captured=[]
    def take_features(module,inputs,output):
        captured[:]=[output]
    handle=model.model[1].sub[16].register_forward_hook(take_features)
    # Auxiliary spatial domain labels are available for real LR without HR labels.
    classifier=torch.nn.Sequential(torch.nn.Conv2d(64,24,1),torch.nn.LeakyReLU(.15),torch.nn.Conv2d(24,1,1)).cuda()
    params=list(model.parameters())+list(classifier.parameters())
    optimizer=torch.optim.Adam([{'params':list(model.parameters())},{'params':list(classifier.parameters())}],lr=rate,foreach=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=512)
    start=time.time()
    for step in range(1,steps+1):
        for group_index,group in enumerate(optimizer.param_groups):
            group['lr']=(4 if group_index else 1)*rate*(.13+.87*.5*(1+np.cos(np.pi*(step-1)/steps)))
        X,Y=protected_batch(pairs,guards,real,rng,ordinary,source,unpaired,side)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            orig=ref(X[:ordinary])
        optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            with torch.autocast('cuda',dtype=torch.float16):
                pred=model(X)
                logits=classifier(captured[0])
            logits=F.avg_pool2d(logits.float()[:,:,4:-4,4:-4],8)
            labels=torch.ones_like(logits)
            labels[:ordinary]=0
            aux=F.binary_cross_entropy_with_logits(logits,labels)
            loss=supervised(pred,Y,orig,ordinary,anchor)+(.75 if stage==2 else 1.)*local_protection(pred,Y,orig)+.018*aux
            if unpaired:
                observed=X[-unpaired:,:,5:-5,5:-5]
                err=render(pred[-unpaired:])[:,:,5:-5,5:-5]-observed
                loss=loss+(.42 if stage==2 else .28)*err.abs().mean()
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params,1.)
        scaler.step(optimizer)
        scaler.update()
        captured.clear()
        if step%200==0:
            print('step',step,'loss',round(float(loss.detach()),5),'classification',round(float(aux.detach()),3),'seconds',round(time.time()-start,1),flush=True)
        if step in {160,steps//4,steps//2,steps*3//4,steps}:
            best=select_checkpoint(model,checkpoint_anchor,checks,base,best,step)
    R.save(model,'work/last_raw.pt')
    handle.remove()
    print('finished stage',stage,'best source gain',best,flush=True)






def build_hard_examples(model,ref,pairs,guards,side,seed):
    """Mine ordinary failures on the training scenes, including nearly flat backgrounds."""
    rng=np.random.RandomState(seed)
    backgrounds=[]
    for i,raw in enumerate(R.fit_hr(40)):
        for variant in range(3):
            n=min(768,*raw.shape[:2])//8*8
            y=rng.randint(raw.shape[0]-n+1);x=rng.randint(raw.shape[1]-n+1)
            h=raw[y:y+n,x:x+n].copy()
            # Choose dark and bright background colours from the scene's own pixels.
            shade=float(rng.uniform(1,24) if variant==0 else rng.uniform(76,99))
            color=np.percentile(h.reshape(-1,3),shade,axis=0)
            tiny=cv2.resize(h,(5,5),interpolation=cv2.INTER_AREA).astype(np.float32)
            ramp=cv2.resize(tiny,(n,n),interpolation=cv2.INTER_CUBIC)
            bg=color+rng.choice([0.,.015,.06,.13])*(ramp-ramp.mean((0,1)))
            if variant==2:
                # Defocused backgrounds retain real scene colours and broad structure.
                small=cv2.resize(h,(n//4,n//4),interpolation=cv2.INTER_AREA)
                small=cv2.GaussianBlur(small,(0,0),rng.uniform(1.2,5.0))
                bg=cv2.resize(small,(n,n),interpolation=cv2.INTER_CUBIC).astype(np.float32)
                fine=h.astype(np.float32)-cv2.GaussianBlur(h,(5,5),1.).astype(np.float32)
                bg+=rng.uniform(.045,.35)*fine
                if i%2==0:
                    bg=color+.48*(bg-bg.mean((0,1)))
            yy,xx=np.ogrid[-1:1:complex(0,n),-1:1:complex(0,n)]
            distance=((yy-rng.uniform(-.3,.3))/rng.uniform(.34,.72))**2+((xx-rng.uniform(-.3,.3))/rng.uniform(.34,.72))**2
            mask=np.clip((1-distance)*rng.uniform(2,18),0,1)[:,:,None]
            hr=np.rint(np.clip(h*mask+bg*(1-mask),0,255)).astype(np.uint8)
            backgrounds.append((as_bytes(hr),as_bytes(R.bicubic(hr))))
    bank=[]
    difficulty=[]
    pool=[(h,b) for h,s,b in pairs]+backgrounds+guards[::5]
    span=side+12
    for h,b in pool:
        if min(b.shape[-2:])<span:
            continue
        locations=[(rng.randint(b.shape[1]-span+1),rng.randint(b.shape[2]-span+1)) for _ in range(6)]
        crops=pack([b[:,y:y+span,x:x+span] for y,x in locations])
        truths=pack([h[:,4*y:4*(y+span),4*x:4*(x+span)] for y,x in locations])
        with torch.autocast('cuda',dtype=torch.float16):
            a=ref(crops)[:,:,24:-24,24:-24].float()
            p=model(crops)[:,:,24:-24,24:-24].float()
        w=a.new_tensor([.299,.587,.114])[None,:,None,None]
        drift=((p-a)*w).sum(1).square().mean((1,2))
        noise=((truths[:,:,24:-24,24:-24]-a)*w).sum(1).square().mean((1,2))
        rank=drift/(noise+.00005)
        for j in torch.topk(rank,2).indices.tolist():
            difficulty.append(float(rank[j]))
            y,x=locations[j]
            bank.append((h[:,4*y:4*(y+span),4*x:4*(x+span)].contiguous(),b[:,y:y+span,x:x+span].contiguous()))
    keep=np.argsort(difficulty)[::-1][:max(1,len(bank)//2)]
    bank=[bank[i] for i in keep]
    print('mined ordinary training crops',len(bank),flush=True)
    return bank



def spatial_only(hr):
    """The blur-only model used in the first training stage."""
    d=np.abs((np.arange(16,dtype=np.float32)-7.5)/4)
    k=np.where(d<=1,1.5*d**3-2.5*d**2+1,-.5*d**3+2.5*d**2-4*d+2)
    k/=k.sum()
    x=cv2.sepFilter2D(hr,cv2.CV_32F,k,k,borderType=cv2.BORDER_REFLECT)
    x=cv2.GaussianBlur(x[2::4,2::4],(5,5),.55,borderType=cv2.BORDER_REFLECT)
    return np.rint(np.clip(x,0,255)).astype(np.uint8)


def warm_start():
    torch.manual_seed(101)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    rng=np.random.RandomState(9011)
    pairs=[]
    for raw in R.fit_hr(40):
        h=np.ascontiguousarray(raw[:raw.shape[0]//8*8,:raw.shape[1]//8*8])
        pairs.append((as_bytes(h),as_bytes(spatial_only(h)),as_bytes(R.bicubic(h))))
    ref=R.load().to(memory_format=torch.channels_last)
    net=R.load().to(memory_format=torch.channels_last)
    optimizer=torch.optim.Adam(net.parameters(),lr=.0001,fused=True)
    net.requires_grad_(True)
    scaler=torch.amp.GradScaler('cuda',init_scale=512)
    for step in range(1,1401):
        optimizer.param_groups[0]['lr']=.0001*(.12+.88*.5*(1+np.cos(np.pi*(step-1)/1400)))
        X,Y=training_batch(pairs,[],rng,4,8,0,48)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            original=ref(X[:4])
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.float16):
            pred=net(X)[:,:,12:-12,12:-12].float()
            gt=Y[:,:,12:-12,12:-12]
            delta=pred-gt
            w=gt.new_tensor([.299,.587,.114])[None,:,None,None]
            y_error=(delta*w).sum(1)
            rgb_mae=delta.abs().mean((1,2,3))
            y_rmse=(y_error.square().mean((1,2))+1.e-6).sqrt()
            per_patch=.45*rgb_mae+.55*y_rmse
            teacher=original[:,:,12:-12,12:-12].float()
            floor=((teacher-gt[:4])*w).sum(1).square().mean((1,2)).add(.00016).sqrt()
            scale=(.035/floor).clamp(.35,2.)
            drift=(pred[:4]-teacher).abs().mean((1,2,3))
            loss=per_patch[4:].mean()+((.55*per_patch[:4]+.55*drift)*scale).mean()
        optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        scaler.step(optimizer)
        scaler.update()
        if step in (700,1400):
            R.save(net,'submission/edited.pt')
            print('blur-only warm start saved',step,flush=True)


def tune_readout(check_raw=True):
    """Recalibrate the last RGB convolution with a regularized least-squares fit."""
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    checks=make_checks(pipeline.degrade)
    ref=R.load().to(memory_format=torch.channels_last)
    net=R.load().to(memory_format=torch.channels_last)
    base=scores(ref,checks)
    net.load_state_dict(torch.load('submission/edited.pt',map_location='cuda',weights_only=True))
    initial=scores(net,checks)-base
    best=float(initial[:,0].mean())
    pairs=make_pairs(881)
    guards=make_guard_pairs(4334)
    starts=['submission/edited.pt']
    if check_raw and Path('work/last_raw.pt').exists():
        starts.append('work/last_raw.pt')
    for path in starts:
        net.load_state_dict(torch.load(path,map_location='cuda',weights_only=True))
        last=net.model[10]
        features=[]
        def capture(module,args):
            features[:]=[args[0]]
        handle=last.register_forward_pre_hook(capture)
        stats=[R._new(64,3) for _ in range(3)]
        rng=np.random.RandomState(444)
        torch.manual_seed(444)
        for it in range(180):
            # Four ordinary (including two graphic/soft guards), four source.
            X,Y=protected_batch(pairs,guards,[],rng,4,4,0,64)
            out=net(X)
            teacher=ref(X[:4])
            z=features[0].permute(0,2,3,1)
            for j in range(8):
                ys=torch.randint(24,z.shape[1]-24,(2048,),device='cuda')
                xs=torch.randint(24,z.shape[2]-24,(2048,),device='cuda')
                cols=torch.stack([z[j,ys+i,xs+k] for i in (-1,0,1) for k in (-1,0,1)],-1).reshape(len(xs),-1)
                cols=torch.cat([cols,torch.ones_like(cols[:,:1])],1)
                outcome=Y[j].permute(1,2,0)[ys,xs]
                if j<4:
                    pred=teacher[j].permute(1,2,0)[ys,xs]
                    scale=1/(.00015+float((outcome-pred).square().mean()))
                    outcome=.35*outcome+.65*pred
                else:
                    scale=1/(.0003+float((outcome-out[j].permute(1,2,0)[ys,xs]).square().mean()))
                residual=outcome-out[j].permute(1,2,0)[ys,xs]
                G,B=stats[0 if j>=4 else 1 if j>=2 else 2]
                G.add_((cols.T@cols).double(),alpha=scale)
                B.add_((cols.T@residual).double(),alpha=scale)
        # A constant RGB patch is an ordinary observation with a known HR value.
        # Its colour is ambiguous on the source; constrain the ordinary DC response.
        DC,DB=R._new(64,3)
        for block in range(24):
            colors=[]
            for _ in range(12):
                h=pairs[rng.randint(len(pairs))][0]
                colors.append(h[:,rng.randint(h.shape[1]),rng.randint(h.shape[2])])
            X=torch.stack(colors).float()[:,:,None,None].expand(-1,-1,56,56).contiguous(memory_format=torch.channels_last)/255
            pred=net(X)
            goal=ref(X)
            z=features[0]
            cy,cx=z.shape[2]//2,z.shape[3]//2
            A=z[:,:,cy-1:cy+2,cx-1:cx+2].reshape(len(X),-1)
            A=torch.cat([A,torch.ones_like(A[:,:1])],1)
            residual=(goal-pred)[:,:,cy,cx]
            DC+=(A.T@A).double()
            DB+=(A.T@residual).double()
        DB/=DC[-1,-1].item()
        DC/=DC[-1,-1].item()
        # Keep changes measured against the same absolute scale in each domain.
        for G,B in stats:
            total=G[-1,-1].item()
            G.div_(total); B.div_(total)
        cached=[]
        for hr,s,b in checks:
            out=net(torch.stack([s,b]))
            cached.append((hr,out,features[0].half()))
        handle.remove()
        old_w=last.weight.detach().clone()
        old_b=last.bias.detach().clone()
        for ordinary_weight in [.4,1.5,5.]:
            G=stats[0][0]+ordinary_weight*(stats[1][0]+stats[2][0]+.15*DC)
            B=stats[0][1]+ordinary_weight*(stats[1][1]+stats[2][1]+.15*DB)
            for ridge in [.0002,.002]:
                sol=R._solve(G,B,ridge).float()
                dw=sol[:-1].T.reshape_as(last.weight)
                db=sol[-1]
                for fraction in [.55,1.]:
                    vals=[]
                    for hr,out,z in cached:
                        adjusted=out+fraction*F.conv2d(z.float(),dw,db,padding=1)
                        vals.append([R.psnr_y(y,hr,24) for y in adjusted])
                    gain=np.array(vals).reshape(-1,3,2).mean(1)-base
                    sg,bg=gain.mean(0)
                    if bg>=-.70 and gain[:,1].min()>=-3.8 and sg>best+.015:
                        last.weight.copy_(old_w+fraction*dw)
                        last.bias.copy_(old_b+fraction*db)
                        R.save(net,'submission/edited.pt')
                        best=float(sg)
                        print('readout accepted',path,ordinary_weight,ridge,fraction,'gains',np.round(gain.mean(0),3),'ordinary',np.round(gain[:,1],2),flush=True)
        del cached
        print('readout finished',path,'best source gain',best,flush=True)



import cv2
import torch.nn.functional as F
from degrade import degrade


def tiled(net, img):
    x=R.to_t(img)
    h,w=x.shape[-2:]
    out=torch.empty(3,4*h,4*w,device=x.device)
    for y in range(0,h,192):
        for j in range(0,w,192):
            y1,j1=min(h,y+192),min(w,j+192)
            a,b=max(0,y-24),max(0,j-24)
            pred=net(x[None,:,a:min(h,y1+24),b:min(w,j1+24)])[0]
            out[:,4*y:4*y1,4*j:4*j1]=pred[:,4*(y-a):4*(y1-a),4*(j-b):4*(j1-b)]
    return out


def full_prediction(net,img):
    try:
        return net(R.to_t(img)[None])[0]
    except torch.cuda.OutOfMemoryError:
        pass
    torch.cuda.empty_cache()
    print('Using overlapping tiles for frame shape',img.shape,flush=True)
    return tiled(net,img)

def audit():
    from pathlib import Path
    net=R.load().to(memory_format=torch.channels_last)
    sd=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    params=net.state_dict()
    assert sd.keys()==params.keys()
    assert all(sd[k].shape==v.shape and torch.isfinite(sd[k]).all() for k,v in params.items())
    print('state verified',len(sd),'tensors',sum(v.numel() for v in sd.values()),'values; bytes',Path('submission/edited.pt').stat().st_size,flush=True)
    ref=R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(sd,strict=True)
    torch.backends.cudnn.allow_tf32=True
    hold=R.fit_hr()[40:]
    rows=[]
    for i,h in enumerate(hold):
        h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        row=[]
        for lr in [degrade(h),R.bicubic(h)]:
            for m in (ref,net):
                row.append(R.psnr_y(full_prediction(m,lr),R.to_t(h)))
        rows.append(row)
        print('full',40+i,np.round(row,3),flush=True)
    rows=np.array(rows)
    print('full means',rows.mean(0),'deltas',rows[:,1::2].mean(0)-rows[:,::2].mean(0),flush=True)
    vals=[]
    for i,lr in enumerate(R.targets()):
        val=[]
        for m in (ref,net):
            sr=full_prediction(m,lr)
            pred=degrade(R.to_img(sr))
            x=R.to_t(lr)
            w=x.new_tensor([.299,.587,.114])[:,None,None]
            delta=((R.to_t(pred)-x)*w).sum(0)[4:-4,4:-4]
            y=(sr.clamp(0,1)*w).sum(0)
            detail=(y[1:,1:]-y[1:,:-1]).abs().mean()
            val.extend([float(delta.square().mean().sqrt()*255),float(detail*255),float(delta.mean()*255)])
        vals.append(val)
    print('target full per image [cycle RMSE, HR abs horizontal gradient, signed cycle mean] original then edited',np.round(vals,3),'mean',np.mean(vals,0),flush=True)
    print('real fit/check means',np.mean(vals[:16],0),np.mean(vals[16:],0),flush=True)
    R.compare(degrade,20)



    return rows

def uncertainty_check():
    reference=R.load().to(memory_format=torch.channels_last)
    edited=R.load().to(memory_format=torch.channels_last)
    edited.load_state_dict(torch.load('submission/edited.pt',map_location='cuda',weights_only=True))
    rows=[]
    for h in R.fit_hr()[40:]:
        y,x=(np.array(h.shape[:2])-640)//8*4
        crop=np.ascontiguousarray(h[y:y+640,x:x+640])
        hr=R.to_t(crop)
        # Vary the spatial kernel and the nonlinear strength independently.
        soft=cv2.GaussianBlur(crop.astype(np.float32),(17,17),2.25,borderType=cv2.BORDER_REFLECT)
        point=np.clip(cv2.resize(soft,None,fx=.25,fy=.25,interpolation=cv2.INTER_LINEAR)/255,0,1)
        k=np.abs((np.arange(16,dtype=np.float32)-7.5)/4)
        k=np.where(k<=1,1.5*k**3-2.5*k**2+1,-.5*k**3+2.5*k**2-4*k+2)
        k/=k.sum()
        pre=cv2.sepFilter2D(crop,cv2.CV_32F,k,k,borderType=cv2.BORDER_REFLECT)[2::4,2::4]
        post=np.clip(cv2.GaussianBlur(pre,(5,5),.55,borderType=cv2.BORDER_REFLECT)/255,0,1)
        vals=[]
        for a,slope in [(post,1.4),(post,1.55),(post,1.7),(point,1.55)]:
            v=a**slope
            lr=R.to_t(np.rint(255*v/(v+(1-a)**slope)).astype(np.uint8))[None]
            vals.append(R.psnr_y(edited(lr)[0],hr,24)-R.psnr_y(reference(lr)[0],hr,24))
        rows.append(vals)
    print('alternative source gains [slope1.4, nominal1.55, slope1.7, HR Gaussian2.25]',np.mean(rows,0),flush=True)



def main():
    import shutil

    example=R.fit_hr(1)[0]
    for h,w in [(8,8),(16,24),(64,80)]:
        lr=pipeline.degrade(example[:h,:w])
        assert lr.shape==(h//4,w//4,3) and lr.dtype==np.uint8
        assert np.array_equal(lr,pipeline.degrade(example[:h,:w]))
    work=Path('work')
    marker=work/'adapt.stage'
    raw=work/'last_raw.pt'
    backup=work/'pre_refine.pt'
    if marker.exists():
        stage=marker.read_text().strip()
    else:
        stage='refine' if raw.exists() else 'warm'
    if stage=='warm':
        warm_start()
        marker.write_text('protect')
        print('Warm start complete. Run adapt.py again for the protected edit.',flush=True)
        return
    if stage=='protect':
        adapt_stage(1,3200,.00012,5,5,2,64,.85)
        marker.write_text('refine')
        print('Protected edit complete. Run adapt.py again for refinement.',flush=True)
        return
    if stage=='refine':
        shutil.copyfile('submission/edited.pt',backup)
        adapt_stage(2,1900,.00008,4,6,2,72,.85)
        marker.write_text('readout')
    tune_readout()
    rows=audit()
    ordinary=float((rows[:,3]-rows[:,2]).mean())
    if ordinary<-.84 and backup.exists():
        fallback=R.load()
        fallback.load_state_dict(torch.load(backup,map_location='cuda',weights_only=True))
        R.save(fallback,'submission/edited.pt')
        print('Restored prior checkpoint after full-frame retention check.',flush=True)
        audit()
    uncertainty_check()
    for artifact in [raw,backup,marker]:
        artifact.unlink(missing_ok=True)
    print('Final checkpoint and verification complete.',flush=True)


if __name__=="__main__":
    main()




