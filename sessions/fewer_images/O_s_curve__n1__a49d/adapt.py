import os
import time
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade


def byte_tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).cuda()


def rms(x):
    return (x.square().mean(tuple(range(1,x.ndim)))+1e-8).sqrt()


def luma(e):
    return .299*e[:,0]+.587*e[:,1]+.114*e[:,2]


def make_pairs(images):
    return [(byte_tensor(h),byte_tensor(degrade(h)),byte_tensor(R.bicubic(h))) for h in images]


def soft_version(h,i):
    # Augment easy-to-reconstruct input where a small tone error costs many dB.
    scale=[4,8,24,40][i%4]
    h2=h[:h.shape[0]//scale*scale,:h.shape[1]//scale*scale]
    small=cv2.resize(h2,(h2.shape[1]//scale,h2.shape[0]//scale),interpolation=cv2.INTER_AREA)
    return cv2.resize(small,(h.shape[1],h.shape[0]),interpolation=cv2.INTER_CUBIC)


def patches(data, soft, rng, P, B, clean):
    xs,ys=[],[]
    for j in range(B):
        i=rng.randint(len(data))
        h,d,b=(soft if rng.rand()<(.28 if j<clean else .025) else data)[i]
        v=b if j<clean else d
        y,x=rng.randint(v.shape[1]-P+1),rng.randint(v.shape[2]-P+1)
        low=v[:,y:y+P,x:x+P]
        high=h[:,4*y:4*(y+P),4*x:4*(x+P)]
        if rng.rand()<.5: low,high=low.flip([1]),high.flip([1])
        if rng.rand()<.5: low,high=low.flip([2]),high.flip([2])
        if rng.rand()<.5: low,high=low.transpose(1,2),high.transpose(1,2)
        xs.append(low);ys.append(high)
    return torch.stack(xs).float()/255.,torch.stack(ys).float()/255.


def validation(hrs,reference):
    vals=[]
    for h in hrs:
        b,d=R.bicubic(h),degrade(h)
        xs,ys=[],[]
        for fy in [.08,.49,.91]:
            for fx in [.07,.51,.93]:
                y,x=int((len(b)-72)*fy),int((b.shape[1]-72)*fx)
                ys.extend([R.to_t(h[4*y:4*y+288,4*x:4*x+288])]*2)
                xs.extend([R.to_t(im[y:y+72,x:x+72]) for im in (b,d)])
        X,H=torch.stack(xs),torch.stack(ys)
        ref=patch_mse(reference,X,H)
        vals.append((X,H,ref))
    return vals


def patch_mse(net,X,H):
    errors=[]
    # Pool squared errors across nine locations before converting to dB.
    for x,h in zip(X.split(6),H.split(6)):
        sr=net(x).clamp(0,1).mul(255).round().div(255)
        e=luma(sr-h)[:,16:-16,16:-16]
        errors.append(e.square().mean((1,2)))
    return torch.cat(errors).reshape(-1,2).mean(0).cpu().numpy()


def evaluate(net,vals):
    return np.stack([10*np.log10((ref+1e-12)/(patch_mse(net,x,h)+1e-12)) for x,h,ref in vals])


def camera(x):
    # Interior implementation of the separable 15-tap blur followed by
    # half-pixel bilinear sampling. Training discards the padded margin.
    k = cv2.getGaussianKernel(15,2.1).ravel()
    k = torch.as_tensor(np.convolve(k,[.5,.5]),device=x.device,dtype=x.dtype)
    kernel=(k[:,None]*k[None,:])[None,None].repeat(3,1,1,1)
    u=F.conv2d(F.pad(x.clamp(0,1),(6,6,6,6),mode='reflect'),kernel,stride=4,groups=3)
    a=u.clamp_min(1e-7)**1.65
    b=(1-u).clamp_min(1e-7)**1.65
    return a/(a+b)


def train(steps=3200):
    torch.manual_seed(517)
    rng=np.random.RandomState(517)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    cv2.setNumThreads(1)
    os.makedirs('submission',exist_ok=True)
    os.makedirs('work',exist_ok=True)
    reference,net=R.load(),R.load()
    hrs=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()]
    vals=validation(hrs[40:],reference)
    data=make_pairs(hrs[:40])
    soft=make_pairs([soft_version(h,i) for i,h in enumerate(hrs[:40])])
    real=R.to_t(R.targets()[0])
    ps=list(net.parameters())
    for p in ps:p.requires_grad_(True)
    head=torch.nn.Conv2d(64,1,1).cuda()
    features=[]
    hook=net.model[1].register_forward_hook(lambda m,args,out: features.append(out))
    allp=ps+list(head.parameters())
    opt=torch.optim.Adam([{'params':ps},{'params':head.parameters()}],fused=True)
    ema=[p.detach().clone() for p in ps]
    best=-1e9
    begin=time.time()
    nb=5
    for i in range(1,steps+1):
        # Reserve the rightmost 30% of the actual frame for a spatial check.
        P=48 if i<=1900 else 56
        X,Y=patches(data,soft,rng,P,12,nb)
        yr=rng.randint(real.shape[1]-P+1)
        xr=rng.randint(int(.7*real.shape[2])-P+1)
        target=real[:,yr:yr+P,xr:xr+P]
        if rng.rand()<.5:target=target.flip([2])
        if rng.rand()<.5:target=target.transpose(1,2)
        X=torch.cat([X,target[None]],0)
        m=24
        Y=Y[:,:,m:-m,m:-m]
        with torch.autocast('cuda',dtype=torch.float16):
            T=reference(X[:-1]).float()[:,:,m:-m,m:-m]
        base_error=rms(luma(T-Y))
        schedule=.18+.82*(1+np.cos(np.pi*(i-1)/steps))/2
        opt.param_groups[0]['lr']=1.05e-4*schedule
        opt.param_groups[1]['lr']=1e-3*schedule
        features.clear()
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.float16):
            allout=net(X).float()
            out=allout[:-1,:,m:-m,m:-m]
            logits=F.avg_pool2d(head(features[0]).float(),16,8)
            labels=torch.ones_like(logits)
            labels[:nb]=0
            cls=F.binary_cross_entropy_with_logits(logits,labels)
        with torch.enable_grad():
            e=out-Y
            drift=out[:nb]-T[:nb]
            sr=rms(luma(e)); rgb=rms(e)
            # Start by learning the distinct source inverse, then enforce a
            # relative bicubic error allowance on the easy as well as hard patches.
            warm=((e[nb:].abs().mean()+.7*sr[nb:].mean())
                  +.30*e[:nb].abs().mean()+.85*drift.abs().mean())*12.
            floor=.0045
            denom=(base_error.square()+floor**2).sqrt()
            rel=(sr[:nb].square()+floor**2).sqrt()/denom[:nb]
            move=(rms(luma(drift))+.15*rms(drift))/denom[:nb]
            protect=.65*F.relu(rel-1.035).mean()+.40*F.relu(move-.42).mean()
            fit=((sr[nb:]+.26*rgb[nb:])/base_error[nb:].clamp_min(.032)).mean()
            guarded=fit+protect+.12*(sr[:nb]/denom[:nb]).mean()
            mix=float(np.clip((i-360)/550,0.,1.))
            cyc=camera(allout[-1:])[:,:,6:-6,6:-6]-target[None,:,6:-6,6:-6]
            # Tolerate one code of rounding / forward-model error.
            consistency=F.relu(cyc.abs()-1/255.).mean()
            loss=(1-mix)*warm+mix*guarded+.16*cls+(2.2*mix)*consistency
        opt.zero_grad(set_to_none=True)
        loss.backward(gradient=torch.full_like(loss,32.))
        torch._foreach_mul_([p.grad for p in allp],1/32.)
        torch.nn.utils.clip_grad_norm_(allp,1.,error_if_nonfinite=True)
        opt.step()
        torch._foreach_lerp_(ema,ps,.025)
        features.clear()
        if i%200==0:print('step',i,'loss',round(float(loss),3),'cls',round(float(cls),3),'seconds',round(time.time()-begin),flush=True)
        if i in [300,900,1500,2200,2700,steps]:
            raw=[p.detach().clone() for p in ps]
            torch._foreach_copy_(ps,ema)
            # Remove the training hook during evaluation so features are not retained.
            hook.remove()
            db=evaluate(net,vals)
            print('check',i,'bicubic',db[:,0].round(2),'model',db[:,1].round(2),'mean',db.mean(0).round(3),flush=True)
            R.save(net,'work/trained.pt')
            for gain in [1.,.92,.84,.76,.65,.52,.40,.28,.18]:
                if gain<1.:
                    for p,old,avg in zip(ps,reference.parameters(),ema):
                        p.copy_(old.lerp(avg,gain))
                    db=evaluate(net,vals)
                clean,modeled=db.mean(0)
                if clean>=-.65 and db[:,0].min()>=-3.5:
                    if modeled>best:
                        R.save(net,'submission/edited.pt')
                        best=modeled
                        print('accepted',i,'gain',gain,'bic/model',clean,modeled,flush=True)
                    break
            torch._foreach_copy_(ps,raw)
            del raw
            hook=net.model[1].register_forward_hook(lambda mod,args,out: features.append(out))
    hook.remove()
    print('best',best,flush=True)


def augmented(h,i,kind):
    rng=np.random.RandomState(3401+117*i+kind)
    u=h.astype(np.float32)/255.
    p=rng.uniform(.75,1.85)
    a,b=u**p,(1-u)**p
    u=(a/(a+b)*rng.uniform(.82,1.18,(1,1,3)).astype(np.float32)+rng.uniform(-.06,.06,(1,1,3)).astype(np.float32)).clip(0,1)
    if kind==0:
        u=cv2.GaussianBlur(u,(0,0),rng.uniform(.6,2.3))
    elif i%4==0:
        u=cv2.resize(u,(max(3,u.shape[1]//10),max(3,u.shape[0]//10)),interpolation=cv2.INTER_AREA)
        u=cv2.resize(u,(h.shape[1],h.shape[0]),interpolation=cv2.INTER_CUBIC)
    elif i%4==1:
        u=cv2.GaussianBlur(u,(0,0),rng.uniform(2.5,6.5))
        u=np.rint(u*12)/12
    else:
        u=cv2.GaussianBlur(u,(0,0),rng.uniform(2.5,9))
    return np.rint(u.clip(0,1)*255).astype(np.uint8)


def refine(steps=2350):
    rng=np.random.RandomState(8181)
    torch.manual_seed(8181)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    cv2.setNumThreads(1)
    hs=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()]
    data=[make_pairs(hs[:40])]
    for kind in range(2):
        data.append(make_pairs([augmented(h,i,kind) for i,h in enumerate(hs[:40])]))
    data.append(make_pairs([soft_version(h,i) for i,h in enumerate(hs[:40])]))
    base,net=R.load(),R.load()
    vals=validation(hs[40:],base)
    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    prior=evaluate(net,vals)
    best=prior.mean(0)[1] if prior.mean(0)[0]>=-.65 else -1e9
    net.load_state_dict(torch.load('work/trained.pt',map_location='cpu',weights_only=True))
    # Freeze the learned low-level filters and the first twelve RRDBs.
    for module in list(net.model[1].sub)[12:]+list(net.model)[2:]:
        for p in module.parameters():p.requires_grad_(True)
    ps=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.Adam(ps,lr=4.5e-5,fused=True)
    ema=[p.detach().clone() for p in ps]
    real=R.to_t(R.targets()[0])
    hard=[]
    P=64
    def sample(kind):
        idx=rng.randint(40)
        h,d,b=data[kind][idx]
        return kind,idx,rng.randint(d.shape[1]-P+1),rng.randint(d.shape[2]-P+1)
    def take(desc):
        kind,idx,y,x=desc
        h,d,b=data[kind][idx]
        crops=[h[:,4*y:4*(y+P),4*x:4*(x+P)],b[:,y:y+P,x:x+P],d[:,y:y+P,x:x+P]]
        if rng.rand()<.5:crops=[v.flip([2]) for v in crops]
        if rng.rand()<.5:crops=[v.flip([1]) for v in crops]
        if rng.rand()<.5:crops=[v.transpose(1,2) for v in crops]
        return crops
    start=time.time()
    for i in range(1,steps+1):
        # Four matched clean/source observations. Replay difficult clean examples
        # found on training imagery and sample one further clean augmentation.
        desc=[sample(rng.choice(4,p=[.60,.22,.13,.05])) for _ in range(4)]
        hard_desc=hard.pop(rng.randint(len(hard))) if hard and rng.rand()<.85 else sample(rng.randint(4))
        desc.extend([hard_desc,sample(rng.choice(4,p=[.12,.24,.42,.22]))])
        hi,bc,dc=zip(*(take(o) for o in desc))
        X=torch.stack(list(bc)+list(dc[:4])).float()/255.
        Y=torch.stack(list(hi)+list(hi[:4])).float()/255.
        y=rng.randint(real.shape[1]-P+1);x=rng.randint(int(.7*real.shape[2])-P+1)
        tx=real[:,y:y+P,x:x+P][None]
        with torch.autocast('cuda',dtype=torch.float16):
            T=base(X).float()[:,:,32:-32,32:-32]
        Y=Y[:,:,32:-32,32:-32]
        scale=rms(luma(T-Y))
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.float16):
            pred=net(torch.cat([X,tx])).float()
        with torch.enable_grad():
            out=pred[:-1,:,32:-32,32:-32]
            err=out-Y
            ey=rms(luma(err)); ec=rms(err)
            den=(scale[:6].square()+.0035**2).sqrt()
            ratio=(ey[:6].square()+.0035**2).sqrt()/den
            drift=out[:6]-T[:6]
            move=(rms(luma(drift))+.16*rms(drift))/den
            protected=.66*F.relu(ratio-1.025).mean()+.60*F.relu(move-.29).mean()
            information=.32+.68*(scale[:4]/.024).clamp(max=1)
            fit=(information*(ey[6:]+.27*ec[6:])/scale[6:].clamp_min(.032)).mean()
            cyc=(camera(pred[-1:])-tx)[:,:,7:-7,7:-7]
            loss=fit+protected+.12*(ey[:6]/den).mean()+1.8*F.relu(cyc.abs()-1/255.).mean()
        for j in np.where((ratio[:6]>1.13).detach().cpu().numpy())[0]:
            if len(hard)>=256:hard.pop(rng.randint(len(hard)))
            hard.append(desc[j])
        opt.param_groups[0]['lr']=4.5e-5*(.2+.8*(1+np.cos(np.pi*(i-1)/steps))/2)
        opt.zero_grad(set_to_none=True)
        loss.backward(gradient=torch.full_like(loss,32.))
        torch._foreach_mul_([p.grad for p in ps],1/32.)
        torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
        opt.step()
        torch._foreach_lerp_(ema,ps,.03)
        if i%250==0:print('refine',i,'loss',round(float(loss),3),'seconds',round(time.time()-start),flush=True)
        if i in [500,1100,1700,steps]:
            raw=[p.detach().clone() for p in ps]
            torch._foreach_copy_(ps,ema)
            db=evaluate(net,vals)
            print('refined',i,'bicubic',db[:,0].round(2),'model',db[:,1].round(2),'mean',db.mean(0).round(2),flush=True)
            R.save(net,'work/refined.pt')
            if db.mean(0)[0]>=-.65 and db[:,0].min()>=-3.5 and db.mean(0)[1]>best:
                best=db.mean(0)[1]
                R.save(net,'submission/edited.pt')
                print('accepted refinement',i,flush=True)
            torch._foreach_copy_(ps,raw)
            del raw
    print('best after refinement',best,flush=True)


def online_patch(h,rng,P):
    # Use a margin so the SSIM/PSNR supervision never sees the augmented crop edge.
    side=4*(P+4)
    y=4*rng.randint((h.shape[1]-side)//4+1)
    x=4*rng.randint((h.shape[2]-side)//4+1)
    u=h[:,y:y+side,x:x+side][None].float()/255.
    if rng.rand()<.5:u=u.flip([3])
    if rng.rand()<.5:u=u.transpose(2,3)
    return u


def photometry(u,rng):
    p=rng.uniform(.65,2.)
    a=u.clamp(0,1)**p
    b=(1-u).clamp(0,1)**p
    u=a/(a+b)
    if rng.rand()<.42:
        anchor=u[:,:,rng.randint(u.shape[2]),rng.randint(u.shape[3])][:,:,None,None]
        u=anchor+(u-u.mean((2,3),keepdim=True))*rng.uniform(.08,.85)
    gain=torch.as_tensor(rng.uniform(.74,1.28,3),device='cuda',dtype=torch.float32)[None,:,None,None]
    return (u*gain+rng.uniform(-.10,.12)).clamp(0,1)


def spatial(u,rng):
    if rng.rand()<.40:
        q=rng.uniform(1.3,14)
        size=[max(3,int(s/q)) for s in u.shape[-2:]]
        a=F.interpolate(u,size=size,mode='area')
        return F.interpolate(a,size=u.shape[-2:],mode='bicubic',align_corners=False).clamp(0,1)
    sig=float(np.exp(rng.uniform(np.log(.65),np.log(9.))))
    rad=int(np.ceil(3*sig))
    k=torch.arange(-rad,rad+1,dtype=u.dtype,device=u.device)
    k=(-.5*(k/sig)**2).exp();k=k/k.sum()
    a=F.conv2d(F.pad(u,(rad,rad,0,0),mode='reflect'),k.view(1,1,1,-1).repeat(3,1,1,1),groups=3)
    return F.conv2d(F.pad(a,(0,0,rad,rad),mode='reflect'),k.view(1,1,-1,1).repeat(3,1,1,1),groups=3)


def dynamic_fit(steps=2150):
    rng=np.random.RandomState(9108)
    torch.manual_seed(9108)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    base,net=R.load(),R.load()
    hs=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()]
    val=validation(hs[40:],base)
    imgs=[byte_tensor(h) for h in hs[:40]]
    net.load_state_dict(torch.load('submission/edited.pt',weights_only=True,map_location='cpu'))
    before=evaluate(net,val)
    best=before.mean(0)[1] if before.mean(0)[0]>=-.65 else -1e9
    for mod in list(net.model[1].sub)[10:]+list(net.model)[2:]:
        for p in mod.parameters():p.requires_grad_(True)
    ps=[p for p in net.parameters() if p.requires_grad]
    avg=[p.detach().clone() for p in ps]
    opt=torch.optim.Adam(ps,lr=3.8e-5,fused=True)
    target=R.to_t(R.targets()[0])
    ak=.25*R._cubic(np.arange(-7.5,8.)*.25)
    ak=torch.tensor(ak,dtype=torch.float32,device='cuda')
    kernel=(ak[:,None]*ak[None,:])[None,None].repeat(3,1,1,1)
    P=56
    start=time.time()
    for i in range(1,steps+1):
        crops=[]
        for j in range(6):
            u=online_patch(imgs[rng.randint(len(imgs))],rng,P)
            if (j==3 and rng.rand()<.80) or j>=4:
                if rng.rand()<.5:u=photometry(spatial(u,rng),rng)
                else:u=spatial(photometry(u,rng),rng)
                # Include smooth high-key and posterized ordinary images.
                if j>=4 and rng.rand()<.12:
                    levels=rng.randint(8,52)
                    u=(u*levels).round()/levels
            crops.append(u)
        H=(torch.cat(crops).clamp(0,1)*255).round()/255.
        bc=F.conv2d(F.pad(H,(6,6,6,6),mode='reflect'),kernel,stride=4,groups=3).clamp(0,1)
        bc=(bc*255).round()[:,:,2:-2,2:-2]/255.
        dc=(camera(H[:4])*255).round()[:,:,2:-2,2:-2]/255.
        y=rng.randint(target.shape[1]-P+1);x=rng.randint(int(.7*target.shape[2])-P+1)
        tx=target[:,y:y+P,x:x+P][None]
        X=torch.cat([bc,dc,tx])
        Y=H[:,:,32:-32,32:-32]
        # Margin includes 8 HR pixels from the generation crop and 24 from the SR crop.
        with torch.autocast('cuda',dtype=torch.float16):
            teacher=base(X[:-1]).float()[:,:,24:-24,24:-24]
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.float16):
            pred=net(X).float()
        with torch.enable_grad():
            out=pred[:-1,:,24:-24,24:-24]
            e=out[:6]-Y
            scale=rms(luma(teacher[:6]-Y))
            den=(scale.square()+.003**2).sqrt()
            drift=out[:6]-teacher[:6]
            move=(rms(luma(drift))+.18*rms(drift))/den
            ratio=(rms(luma(e)).square()+.003**2).sqrt()/den
            keep=.70*F.relu(ratio-1.025).mean()+.60*F.relu(move-.32).mean()
            s=out[6:]-Y[:4]
            old=teacher[6:]-Y[:4]
            importance=.18+.82*(scale[:4]/.021).clamp(max=1)
            fit=(importance*(rms(luma(s))+.23*rms(s))/rms(luma(old)).clamp_min(.03)).mean()
            cyc=camera(pred[-1:])[:,:,7:-7,7:-7]-tx[:,:,7:-7,7:-7]
            loss=fit+keep+.16*(rms(luma(e))/den).mean()+1.6*F.relu(cyc.abs()-1/255.).mean()
        opt.param_groups[0]['lr']=3.8e-5*(.3+.7*(1+np.cos(np.pi*(i-1)/steps))/2)
        opt.zero_grad(set_to_none=True)
        loss.backward(gradient=torch.full_like(loss,32.))
        torch._foreach_mul_([p.grad for p in ps],1/32.)
        torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
        opt.step()
        torch._foreach_lerp_(avg,ps,.009)
        if i%250==0: print('online',i,'elapsed',round(time.time()-start),'loss',round(float(loss),3),flush=True)
        if i in [400,850,1250,1700,steps]:
            raw=[p.detach().clone() for p in ps]
            torch._foreach_copy_(ps,avg)
            db=evaluate(net,val)
            print('online check',i,'bic',db[:,0].round(2),'model',db[:,1].round(2),'mean',db.mean(0).round(3),flush=True)
            R.save(net,'work/online.pt')
            if db.mean(0)[0]>=-.65 and db[:,0].min()>=-3.5 and db.mean(0)[1]>best:
                R.save(net,'submission/edited.pt')
                best=db.mean(0)[1]
                print('accepted online',i,flush=True)
            torch._foreach_copy_(ps,raw)
            del raw
    print('best',best,flush=True)


def collect(net,base,images):
    rng=np.random.RandomState(831)
    torch.manual_seed(831)
    data=make_pairs(images+[augmented(h,i,0) for i,h in enumerate(images)])
    soft=make_pairs([soft_version(h,i) for i,h in enumerate(images)]+[augmented(h,i,1) for i,h in enumerate(images)])
    # A third subset of ordinary examples has long flat runs and crisp color boundaries.
    arts=[]
    for h in images[::2]:
        art=cv2.GaussianBlur(h,(0,0),2.5)//32*32
        arts.append((art,R.bicubic(art)))
    def tensor(x):return torch.from_numpy(np.ascontiguousarray(x)).cuda().permute(2,0,1)
    artlist=[(tensor(h),tensor(b),tensor(b)) for h,b in arts]
    matrices=[R._new(64,3) for _ in range(3)]
    source_teacher=torch.zeros_like(matrices[1][1])
    zlist=[]
    hook=net.model[10].register_forward_pre_hook(lambda m,args:zlist.append(args[0]))
    nclean,B,P=6,12,40
    target=R.to_t(R.targets()[0])
    k=torch.as_tensor(np.convolve(cv2.getGaussianKernel(15,2.1).ravel(),[.5,.5]),dtype=torch.float32,device='cuda')
    kernel=(k[:,None]*k[None,:])[None,None].repeat(3,1,1,1)
    for n in range(208):
        if n%6==5:
            X,Y=patches(artlist,artlist,rng,P,B,B)
            nc=B
        else:
            X,Y=patches(data,soft,rng,P,B,nclean)
            nc=nclean
        if n%6==4:
            # Vary the high-frequency amplitude and the average color independently.
            # These soft ordinary patches constrain the response on gentle gradients.
            low=F.avg_pool2d(F.pad(X,(6,6,6,6),mode='reflect'),13,1)
            mean=low.mean((2,3),keepdim=True)
            bg=mean.roll(2,0)
            amp=torch.rand((B,1,1,1),device='cuda')**2
            X=(bg+(low-mean)*torch.rand((B,1,1,1),device='cuda')+(X-low)*amp*.28).clamp(0,1)
            X=(X*255).round()/255.
            Y=F.interpolate(X,scale_factor=4,mode='bicubic',align_corners=False).clamp(0,1)
            nc=B
        yr=rng.randint(target.shape[1]-P+1)
        xr=rng.randint(int(.7*target.shape[2])-P+1)
        real=target[:,yr:yr+P,xr:xr+P][None]
        x=torch.cat([X,real])
        T=base(X)
        O=net(x)
        z=zlist.pop()
        actual=O[-1:].clamp(0,1)
        blurred=F.conv2d(F.pad(actual,(6,6,6,6),mode='reflect'),kernel,stride=4,groups=3)
        left=real**(1/1.65);right=(1-real)**(1/1.65)
        residual=F.interpolate(left/(left+right)-blurred,scale_factor=4,mode='bilinear',align_corners=False)
        E=torch.cat([.82*T[:nc]+.18*Y[:nc]-O[:nc],Y[nc:]-O[nc:B],residual])
        # Relative-error weighting limits the leverage of highly textured patches.
        level=rms(luma((T-Y)[:,:,16:-16,16:-16])).clamp_min(.007)
        w=torch.cat([.037/level[:nc],.065/level[nc:].clamp_min(.035),torch.ones(1,device='cuda')])
        ns=192
        ii=torch.arange(B+1,device='cuda')[:,None].expand(-1,ns)
        yy=torch.randint(16,4*P-16,(B+1,ns),device='cuda')
        xx=torch.randint(16,4*P-16,(B+1,ns),device='cuda')
        A=torch.stack([z[ii,:,yy+dy,xx+dx] for dy in [-1,0,1] for dx in [-1,0,1]],-1).flatten(2)
        A=torch.cat([A,torch.ones_like(A[:,:,:1])],2)
        D=E[ii,:,yy,xx]
        for g,sl in enumerate([slice(0,nc),slice(nc,B),slice(B,B+1)]):
            if sl.start==sl.stop:continue
            Z=(A[sl]*w[sl,None,None]).flatten(0,1)
            D1=(D[sl]*w[sl,None,None]).flatten(0,1)
            G,V=matrices[g]
            G.add_((Z.T@Z).double())
            V.add_((Z.T@D1).double())
            if g==1:
                base_delta=(T[nc:]-O[nc:B])[ii[nc:B]-nc,:,yy[nc:B],xx[nc:B]]
                Bt=(base_delta*w[nc:B,None,None]).flatten(0,1)
                source_teacher.add_((Z.T@Bt).double())
    hook.remove()
    return matrices,source_teacher


def readout_validation(net,base,vals):
    features=[]
    hook=net.model[10].register_forward_pre_hook(lambda m,args:features.append(args[0]))
    rng=torch.Generator(device='cuda').manual_seed(805)
    blocks=[]
    for X,H,ref in vals:
        zz=[];yy0=[];baseerr=[]
        for x,h in zip(X.split(6),H.split(6)):
            pred=net(x)
            z=features.pop()
            refpred=base(x)
            ii=torch.arange(len(x),device='cuda')[:,None]
            yy=torch.randint(16,h.shape[-2]-16,(len(x),768),generator=rng,device='cuda')
            xx=torch.randint(16,h.shape[-1]-16,(len(x),768),generator=rng,device='cuda')
            Z=torch.stack([z[ii,:,yy+dy,xx+dx] for dy in [-1,0,1] for dx in [-1,0,1]],-1).flatten(2)
            truth=h[ii,:,yy,xx]
            ys=torch.tensor([.299,.587,.114],device='cuda')
            d=(refpred[ii,:,yy,xx].clamp(0,1).mul(255).round().div(255)-truth)@ys
            baseerr.append(d.square())
            zz.append(Z)
            yy0.append(truth@ys)
        blocks.append((torch.cat(zz).half(),torch.cat(yy0),torch.cat(baseerr).reshape(-1,2,768).mean((0,2))))
    hook.remove()
    return blocks


def probe(blocks,weight,bias):
    ys=torch.tensor([.299,.587,.114],device='cuda')
    w=weight.flatten(1).T
    result=[]
    for z,y,err in blocks:
        out=(z.float()@w+bias).clamp(0,1).mul(255).round().div(255)
        s=((out@ys)-y).square().reshape(-1,2,768).mean((0,2))
        result.append(10*torch.log10((err+1e-12)/(s+1e-12)))
    return torch.stack(result).cpu().numpy()


def calibrate():
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    net,base=R.load(),R.load()
    hs=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()]
    val=validation(hs[40:],base)
    previous=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(previous)
    if os.path.isfile('work/latest.pt'):
        os.remove('work/latest.pt')  # Discard the earlier pilot checkpoint.
    R.save(net,'work/precal.pt')
    prior=evaluate(net,val)
    best=prior.mean(0)[1] if prior.mean(0)[0]>=-.65 else -1e9
    for initial in ['selected','online','refined','last']:
        if initial=='selected':net.load_state_dict(previous)
        else:
            path={'refined':'work/refined.pt','last':'work/trained.pt','online':'work/online.pt'}[initial]
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        conv=net.model[10]
        weight,bias=conv.weight.detach().clone(),conv.bias.detach().clone()
        mats,source_teacher=collect(net,base,hs[:40])
        blocks=readout_validation(net,base,val)
        grid=[]
        for clean in [.5,2.,8.,32.]:
            real=.7
            G=clean*mats[0][0]+mats[1][0]+real*mats[2][0]
            for alpha in [.25,.5,.75,1.]:
                V=clean*mats[0][1]+alpha*mats[1][1]+(1-alpha)*source_teacher+real*alpha*mats[2][1]
                sol=R._solve(G,V,.00015)
                for gain in [.7,1.]:
                    dw=sol[:-1].T.reshape_as(weight).float()*gain
                    dbias=sol[-1].float()*gain
                    db=probe(blocks,weight+dw,bias+dbias)
                    c,d=db.mean(0)
                    if c>=-.83 and db[:,0].min()>=-4.6:
                        grid.append((float(d),clean,alpha,gain,dw,dbias))
        for _,clean,alpha,gain,dw,dbias in sorted(grid,key=lambda v:v[0],reverse=True)[:6]:
            conv.weight.copy_(weight+dw);conv.bias.copy_(bias+dbias)
            db=evaluate(net,val)
            c,d=db.mean(0)
            print(initial,'calibration clean/alpha/gain',clean,alpha,gain,'mean',db.mean(0).round(3),'worst',round(db[:,0].min(),2),flush=True)
            if c>=-.65 and db[:,0].min()>=-3.5 and d>best:
                best=d;R.save(net,'submission/edited.pt')
                print('accepted calibration',initial,clean,alpha,gain,flush=True)
        del blocks
    print('best calibrated gain',best,flush=True)


def final_select():
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32=True
    base=R.load()
    net=R.load()
    hs=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()[40:]]
    pairs=[(R.to_t(h),R.to_t(R.bicubic(h))[None],R.to_t(degrade(h))[None]) for h in hs]
    def score(model):
        return np.array([[R.psnr_y(model(x)[0],gt) for x in [bc,dc]] for gt,bc,dc in pairs])
    reference=score(base)
    candidates=[('calibrated','submission/edited.pt'),('precalibration','work/precal.pt')]
    best=None
    for tag,path in candidates:
        state=torch.load(path,weights_only=True,map_location='cpu')
        net.load_state_dict(state,strict=True)
        assert all(torch.isfinite(p).all().item() for p in state.values())
        scores=score(net)
        delta=scores-reference
        print('full',tag,'deltas',delta.round(3).tolist(),'means',delta.mean(0).round(3),flush=True)
        if delta[:,0].mean()>=-.76 and delta[:,0].min()>=-4.0 and (best is None or delta[:,1].mean()>best[0]):
            best=(delta[:,1].mean(),tag,state,scores)
    if best is None:
        state=torch.load('work/precal.pt',weights_only=True,map_location='cpu')
        original={k:v.cpu() for k,v in base.state_dict().items()}
        for g in [.85,.65,.45,.25,0.]:
            mixed={k:original[k].lerp(v,g) for k,v in state.items()}
            net.load_state_dict(mixed)
            scores=score(net)
            d=scores-reference
            if d[:,0].mean()>=-.76 and d[:,0].min()>=-4.0:
                best=(d[:,1].mean(),'precalibration gain '+str(g),mixed,scores)
                break
    gain,tag,state,scores=best
    net.load_state_dict(state)
    R.save(net,'submission/edited.pt')
    print('FINAL',tag,'base dB',reference.mean(0).round(4),'edited dB',scores.mean(0).round(4),'all',scores.round(3).tolist(),flush=True)
    t=R.targets()[0]
    for label,model in [('original',base),('edited',net)]:
        sr=R.to_img(model(R.to_t(t)[None])[0])
        e=(degrade(sr).astype(np.float32)-t)@np.array([.299,.587,.114])
        y=e[4:-4,4:-4]
        print(label,'target rms bias right-rms structure-rms',np.round([np.sqrt((y*y).mean()),y.mean(),np.sqrt((y[:,360:]**2).mean()),np.sqrt((y[45:175,175:335]**2).mean())],3).tolist(),flush=True)
def run_next_stage():
    import shutil
    os.makedirs('work',exist_ok=True)
    os.makedirs('submission',exist_ok=True)
    marker='work/adaptation_stage.txt'
    stage=0
    if os.path.exists(marker):
        with open(marker,encoding='ascii') as f:
            stage=int(f.read())
    if stage==4:
        print('All four stages finished. The result is submission/edited.pt.')
        return
    if stage not in range(4):
        raise RuntimeError('Invalid adaptation stage marker')
    # Restore the input to a partially finished stage on retry.
    backup='work/precal.pt' if stage==3 else f'work/restart_{stage}.pt'
    if stage==0:
        R.save(R.load(),'submission/edited.pt')
    elif os.path.exists(backup):
        shutil.copyfile(backup,'submission/edited.pt')
    else:
        shutil.copyfile('submission/edited.pt',backup+'.tmp')
        os.replace(backup+'.tmp',backup)
    if stage==0:
        train()
    elif stage==1:
        refine()
    elif stage==2:
        dynamic_fit()
    else:
        calibrate()
        final_select()
    with open(marker+'.tmp','w',encoding='ascii') as f:
        f.write(str(stage+1))
    os.replace(marker+'.tmp',marker)
    if stage in [1,2] and os.path.isfile(backup):
        os.remove(backup)
    print('Finished stage',stage+1,'of 4',flush=True)


if __name__=='__main__':
    run_next_stage()

