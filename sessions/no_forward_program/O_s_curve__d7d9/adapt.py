from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R

# Input tensors are 0..1. This operator is used only on actual target LR
# observations to construct restoration labels during training.
def laplacian(x):
    p = F.pad(x, (1, 1, 1, 1), mode="replicate")
    return 4*x - p[:,:,1:-1,:-2] - p[:,:,1:-1,2:] - p[:,:,:-2,1:-1] - p[:,:,2:,1:-1]

def restore_observation(x):
    # Shared per-channel restoration matched to chroma spacing on real observations.
    # Half-bin ambiguity at clipped endpoints calls for a small finite estimate.
    x = torch.sigmoid(.605 * torch.logit(x.clamp(.15/255,1-.15/255)))
    high = laplacian(x)
    proposal = x + .20*high + .028*laplacian(high)
    lo = -F.max_pool2d(-x,3,1,1)
    hi = F.max_pool2d(x,3,1,1)
    margin = .14*(hi-lo) + .002
    return proposal.maximum(lo-margin).minimum(hi+margin).clamp(0,1)

SRC_CHECK = (1, 7, 11, 17)
STEPS = 1080
TUNE = (120, 360, 720, 1080)
BATCH_HALF = 4
PATCH = 48

def byte_tensor(im):
    return torch.from_numpy(np.ascontiguousarray(im)).to('cuda').permute(2,0,1)

def pick_patch(im, rng, size):
    h,w = im.shape[-2:]
    return rng.randint(h-size+1), rng.randint(w-size+1)

def at(im, y, x, size, scale=1):
    return im[:,scale*y:scale*(y+size), scale*x:scale*(x+size)]

def augment(x, variant):
    if variant & 1: x=x.flip([-2])
    if variant & 2: x=x.flip([-1])
    if variant & 4: x=x.transpose(-1,-2)
    return x

def luma(x):
    return .299*x[:,0:1]+.587*x[:,1:2]+.114*x[:,2:3]

def penalty(delta):
    return torch.sqrt(delta.square()+.002**2).mean()

def make_checks(teacher, targets, lr, hr, extended=False):
    # Fixed-size, disjoint locations provide quick measurements by image.
    rng = np.random.RandomState(183)
    ordinary = []
    source = []
    for ims, dest, ids in [(lr,ordinary,range(32,50 if extended else 40)),(targets,source,range(len(targets)))]:
        for i in ids:
            x = ims[i]
            spots = [pick_patch(x,rng,80) for k in range(4)]
            batch = torch.stack([at(x,y,z,80) for y,z in spots]).float()/255
            if dest is ordinary:
                ref = torch.stack([at(hr[i],y,z,80,4) for y,z in spots]).float()/255
            else:
                ref = teacher(restore_observation(batch)).clamp(0,1)
            orig = teacher(batch)
            dest.append((batch,ref,orig))
    return ordinary,source

def psnr_batch(pred, ref):
    # Each observation is four equal-area interiors from one image.
    py = luma((pred.clamp(0,1)*255).round()/255)
    ry = luma(ref)
    mse = ((py-ry)[:,:,16:-16,16:-16]*(219/255)).square().mean()
    return float(-10*mse.log10())

def measure(net, checks):
    results=[]
    for group in checks:
        orig=[]; adapt=[]
        for x,ref,base in group:
            pred=net(x)
            orig.append(psnr_batch(base,ref))
            adapt.append(psnr_batch(pred,ref))
        results.append((np.array(orig),np.array(adapt)))
    return results

def fit():
    torch.manual_seed(926)
    rng=np.random.RandomState(926)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    print("device",torch.cuda.get_device_name(),flush=True)
    # Stage one uses the first 32 images for updates and eight for calibration.
    images=R.fit_hr(40)
    lr=[byte_tensor(R.bicubic(x)) for x in images]
    hr=[byte_tensor(x) for x in images]
    del images
    targets=[byte_tensor(x) for x in R.targets()]
    source_ids=[i for i in range(len(targets)) if i not in SRC_CHECK]
    teacher=R.load()
    net=R.load()
    checks=make_checks(teacher,targets,lr,hr)
    params=list(net.parameters())
    for p in params: p.requires_grad_(True)
    opt=torch.optim.Adam(params,lr=7e-5)
    scaler=torch.amp.GradScaler('cuda',init_scale=128.)
    best=-np.inf
    for step in range(1,STEPS+1):
        xs=[]; ys=[]; ts=[]
        for k in range(BATCH_HALF):
            i=rng.randint(32)
            y,x=pick_patch(lr[i],rng,PATCH)
            aug=rng.randint(8)
            xs.append(augment(at(lr[i],y,x,PATCH),aug))
            ys.append(augment(at(hr[i],y,x,PATCH,4),aug))
            i=rng.choice(source_ids)
            y,x=pick_patch(targets[i],rng,PATCH)
            ts.append(augment(at(targets[i],y,x,PATCH),rng.randint(8)))
        clean=torch.stack(xs).float()/255
        true_hr=torch.stack(ys).float()/255
        seen=torch.stack(ts).float()/255
        inputs=torch.cat((clean,seen))
        with torch.autocast('cuda',dtype=torch.float16):
            refs=teacher(torch.cat((clean,restore_observation(seen)))).float().clamp(0,1)
        rate=7e-5*(.16+.84*.5*(1+np.cos(np.pi*(step-1)/STEPS)))
        for g in opt.param_groups: g['lr']=rate
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            with torch.autocast('cuda',dtype=torch.float16):
                outputs=net(inputs)
            margin=16
            pred=outputs.float()[:,:,margin:-margin,margin:-margin]
            anchor,pseudo=refs[:,:,margin:-margin,margin:-margin].chunk(2)
            normal,source=pred.chunk(2)
            real=true_hr[:,:,margin:-margin,margin:-margin]
            diff=source-pseudo
            loss=(.80*penalty(normal-real)+.32*penalty(normal-anchor)
                  +.78*penalty(diff)+.32*penalty(luma(diff)))
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params,1.)
        scaler.step(opt)
        scaler.update()
        if step in TUNE:
            # Back off in weight space if a full-strength edit harms validation.
            candidate=None
            for fraction in (1.,.8,.6,.4,.2,.1):
                if fraction<1:
                    if candidate is None:
                        candidate=[p.detach().clone() for p in params]
                    for p,base,tuned in zip(params,teacher.parameters(),candidate):
                        p.copy_(torch.lerp(base,tuned,fraction))
                result=measure(net,checks)
                gb,ga=result[0]; tb,ta=result[1]
                gain=ga-gb
                quality=(ta-tb)[list(SRC_CHECK)].mean()
                print("step",step,"fraction",fraction,"bicubic mean base/edit",gb.mean(),ga.mean(),
                      "per-image delta",np.round(gain,3),"target proxy gain all/heldout",
                      float((ta-tb).mean()),quality,flush=True)
                if gain.mean()>-.48 and np.quantile(gain,.15)>-1.2:
                    if quality>best:
                        R.save(net,"submission/edited.pt")
                        best=quality
                        print('selected step and fraction', step, fraction, flush=True)
                    break
            if candidate is not None:
                for p,v in zip(params,candidate): p.copy_(v)
        elif step%100==0:
            print('step',step,'loss',float(loss),flush=True)
    if not np.isfinite(best):
        raise RuntimeError('No checkpoint passed the ordinary validation margin.')
    # Temporary recovery point for the second stage.
    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    R.save(net,'work/adaptation_start.pt')

def make_mining_bank(net, teacher, lr, hr, rng):
    """Find ordinary patches where the current edit moves far from the original."""
    banks = {}
    for native in (False, True):
        locations = []
        scores = []
        for i in list(range(32))+[41,43]:
            im = hr[i] if native else lr[i]
            for _ in range(5):
                coords = [pick_patch(im,rng,PATCH) for k in range(8)]
                x = torch.stack([at(im,y,z,PATCH) for y,z in coords]).float()/255
                with torch.autocast('cuda',dtype=torch.float16):
                    base = teacher(x).float()[:,:,16:-16,16:-16]
                    out = net(x).float()[:,:,16:-16,16:-16]
                drift = luma(out-base).square().mean((1,2,3)).sqrt()
                if not native:
                    real=torch.stack([at(hr[i],y,z,PATCH,4) for y,z in coords]).float()/255
                    err=luma(base-real[:,:,16:-16,16:-16]).square().mean((1,2,3)).sqrt()
                    drift=drift/(err+.006)
                locations.extend((i,y,z) for y,z in coords)
                scores.extend(drift.tolist())
        rank=np.argsort(scores)[::-1]
        banks[native]=[locations[k] for k in rank[:len(rank)//4]]
    return banks

def repair():
    rng=np.random.RandomState(2401)
    torch.manual_seed(2401)
    images=R.fit_hr()
    lr=[byte_tensor(R.bicubic(x)) for x in images]
    hr=[byte_tensor(x) for x in images]
    del images
    target_images=R.targets()
    targets=[byte_tensor(x) for x in target_images]
    for im in target_images:
        h,w=im.shape[:2]
        im=im[:h//4*4,:w//4*4]
        lr.append(byte_tensor(R.bicubic(im)))
        hr.append(byte_tensor(im))
    source_ids=[i for i in range(20) if i not in SRC_CHECK]
    teacher,net=R.load(),R.load()
    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    params=list(net.parameters())
    opt=torch.optim.Adam(params,lr=4.e-5)
    scaler=torch.amp.GradScaler('cuda',init_scale=128.)
    for p in params: p.requires_grad_(True)
    checks=make_checks(teacher,targets,lr,hr,extended=True)
    score_best=-np.inf
    holdout=np.array([i for i in range(18) if i+32 not in (41,43)])
    for step in range(1,1801):
        if step in (1,601,1101):
            banks=make_mining_bank(net,teacher,lr,hr,rng)
        xs=[]; ys=[]
        for k in range(7):
            native=k>=5
            if k in (1,5):
                i,y,x=banks[native][rng.randint(len(banks[native]))]
            else:
                if k==2:
                    i=rng.choice([41,43])
                elif k==3 or (k==4 and step%2==0):
                    i=50+rng.choice(source_ids)
                else:
                    i=rng.randint(32)
                y,x=pick_patch(hr[i] if native else lr[i],rng,PATCH)
            aug=rng.randint(8)
            img=at(hr[i] if native else lr[i],y,x,PATCH)
            if k==6 and step%3==0:
                img=img[:,PATCH//2:PATCH//2+1,PATCH//2:PATCH//2+1].expand_as(img)
            xs.append(augment(img,aug))
            if not native:
                ys.append(augment(at(hr[i],y,x,PATCH,4),aug))
        ts=[]
        for k in range(4):
            i=rng.choice(source_ids)
            y,x=pick_patch(targets[i],rng,PATCH)
            ts.append(augment(at(targets[i],y,x,PATCH),rng.randint(8)))
        clean=torch.stack(xs).float()/255
        source=torch.stack(ts).float()/255
        inputs=torch.cat((clean,source))
        with torch.autocast('cuda',dtype=torch.float16):
            ref=teacher(torch.cat((clean,restore_observation(source)))).float()[:,:,16:-16,16:-16]
        true=torch.stack(ys).float()[:,:,16:-16,16:-16]/255
        difficulty=luma(ref[:5]-true).square().mean((1,2,3)).sqrt()
        weight=(.032/(difficulty+.006)).clamp(.65,4)
        for g in opt.param_groups:
            g['lr']=4.e-5*(.10+.90*.5*(1+np.cos(np.pi*(step-1)/1800)))
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            with torch.autocast('cuda',dtype=torch.float16):
                out=net(inputs)
            out=out.float()[:,:,16:-16,16:-16]
            residual=out[:7]-ref[:7]
            rms=(luma(residual).square().mean((1,2,3))+1.e-6).sqrt()
            diff=out[7:]-ref[7:].clamp(0,1)
            loss=(.60*penalty(out[:5]-true)+.28*penalty(residual)+.58*(rms[:5]*weight).mean()
                  +.60*rms[5:].mean()+.73*penalty(diff)+.27*penalty(luma(diff)))
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params,1.)
        scaler.step(opt)
        scaler.update()
        if step%200==0: print('refine',step,float(loss),flush=True)
        if step in (400,900,1350,1800):
            snapshot=[p.detach().clone() for p in params]
            for fraction in (1.,.85,.7,.55,.4,.3,.2,.12,.06):
                if fraction<1:
                    for p,base,v in zip(params,teacher.parameters(),snapshot): p.copy_(torch.lerp(base,v,fraction))
                (gb,ga),(tb,ta)=measure(net,checks)
                gain=ga-gb
                quality=(ta-tb)[list(SRC_CHECK)].mean()
                print('refine candidate',step,fraction,'ordinary mean and deltas',round(gain.mean(),3),np.round(gain,2),
                      'target proxy gain reserved',round(quality,3),flush=True)
                if gain[holdout].mean()>-.48 and gain.min()>-3.0 and np.quantile(gain[holdout],.15)>-1.2:
                    if quality>score_best:
                        score_best=quality
                        R.save(net,'submission/edited.pt')
                        print('selected refinement',step,fraction,flush=True)
                    break
            for p,v in zip(params,snapshot): p.copy_(v)
    if not np.isfinite(score_best): raise RuntimeError('Refinement did not pass validation.')

def polish():
    """Calibrate the final convolution against pixel and local-mean RGB residuals."""
    rng=np.random.RandomState(73)
    torch.manual_seed(73)
    torch.backends.cuda.matmul.allow_tf32=False
    teacher,net=R.load(),R.load()
    net.load_state_dict(torch.load("submission/edited.pt",map_location="cpu",weights_only=True))
    layer=net.model[10]
    feats=[]
    hook=layer.register_forward_pre_hook(lambda module,inputs: feats.append(inputs[0]))
    images=R.fit_hr()
    lr=[byte_tensor(R.bicubic(im)) for im in images]
    hr=[byte_tensor(im) for im in images]
    targets=[byte_tensor(im) for im in R.targets()]
    ids=[i for i in range(20) if i not in SRC_CHECK]
    normal=[i for i in range(32)]+[41,43]
    gp,bp=R._new(layer.in_channels,3)
    gs,bs=R._new(layer.in_channels,3)
    for step in range(480):
        source=step%5 in (0,1,2)
        i=rng.choice(ids if source else normal)
        native=not source and step%10==9
        data=targets[i] if source else (hr[i] if native else lr[i])
        y,x=pick_patch(data,rng,64)
        inp=at(data,y,x,64)[None].float()/255
        ref=teacher(restore_observation(inp) if source else inp)
        weight=1.0 if source else 2.4
        if not source and not native:
            true=at(hr[i],y,x,64,4)[None].float()/255
            difficulty=luma(ref-true)[:,:,20:-20,20:-20].square().mean().sqrt().item()
            weight*=np.clip(.025/(difficulty+.006),.7,4)
            ref=torch.lerp(ref,true,.22)
        output=net(inp)
        diff=(ref-output)[0,:,16:-16,16:-16]
        features=feats.pop()[:,:,15:-15,15:-15]
        # The one-pixel feature halo aligns these columns with the unpadded interior.
        z=F.unfold(features,3)[0].reshape(-1,*diff.shape[-2:])
        for Z,D,G,B,number in ((z,diff,gp,bp,2400),
                              (F.avg_pool2d(z[None],8,8)[0],F.avg_pool2d(diff[None],8,8)[0],gs,bs,512)):
            pos=torch.randint(D.shape[1]*D.shape[2],(number,),device='cuda')
            zmat=Z.flatten(1)[:,pos].T.contiguous()
            zmat=torch.cat((zmat,torch.ones((len(pos),1),device='cuda')),1)
            dy=D.flatten(1)[:,pos].T.contiguous()
            G.add_((zmat.T@zmat).double(),alpha=float(weight/number))
            B.add_((zmat.T@dy).double(),alpha=float(weight/number))
    hook.remove()
    update=R._solve(gp+1.6*gs,bp+1.6*bs,.0003)
    checks=make_checks(teacher,targets,lr,hr,extended=True)
    initial=measure(net,checks)
    def mean_color_error():
        errs=[]
        for i in SRC_CHECK:
            x,ref,_=checks[1][i]
            d=net(x).clamp(0,1)-ref
            avg=F.avg_pool2d(d[:,:,16:-16,16:-16],12,12)
            errs.append(float(avg.square().mean().sqrt()*255))
        return float(np.mean(errs))
    best_color=mean_color_error()
    best_gain=0.
    w,b=layer.weight.clone(),layer.bias.clone()
    hold=[i for i in range(18) if i+32 not in (41,43)]
    print('readout initial pooled RGB RMSE',best_color,flush=True)
    for strength in (.35,.7,1.):
        layer.weight.copy_(w)
        layer.bias.copy_(b)
        R._add(layer,strength*update)
        (gb,ga),(_,ta)=measure(net,checks)
        delta=ga-gb
        target_change=(ta-initial[1][1])[list(SRC_CHECK)].mean()
        color=mean_color_error()
        print('readout strength, bicubic mean/worst, incremental reserved proxy gain, pooled RGB RMSE',
              strength,delta[hold].mean(),delta[hold].min(),target_change,color,flush=True)
        if delta[hold].mean()>-.35 and delta[hold].min()>-1.5 and target_change>best_gain and color<best_color:
            R.save(net,'submission/edited.pt')
            best_gain=target_change
            best_color=color
            print('selected readout adjustment',strength,flush=True)
    print('readout best reserved gain',best_gain,flush=True)

def tiled(net, image, size=152, halo=28):
    c,h,w=image.shape
    out=torch.empty((3,h*4,w*4),device=image.device)
    for y in range(0,h,size):
        for x in range(0,w,size):
            a,b=max(y-halo,0),max(x-halo,0)
            y1,x1=min(y+size,h),min(x+size,w)
            patch=image[:,a:min(y1+halo,h),b:min(x1+halo,w)]
            v=net(patch[None])[0]
            out[:,4*y:4*y1,4*x:4*x1]=v[:,4*(y-a):4*(y1-a),4*(x-b):4*(x1-b)]
    return out

def smooth_regions(image):
    c=R.to_t(image)[None]
    y=.299*c[:,0:1]+.587*c[:,1:2]+.114*c[:,2:3]
    chroma=torch.cat([.56433*(c[:,2:3]-y),.71327*(c[:,0:1]-y)],1)
    spread=F.max_pool2d(chroma,5,1,2)+F.max_pool2d(-chroma,5,1,2)
    avg=F.avg_pool2d(c,3,1,1)[0]
    mask=(spread.amax(1)[0]<2/255)&(chroma[0].abs().amax(0)>4/255)&(avg.amin(0)>.012)&(avg.amax(0)<.99)
    idx=mask.flatten().nonzero().flatten()
    if idx.numel()<40: return None
    C=avg.flatten(1)[:,idx].T
    keys=(C*127).long()
    _,rev,cnt=(keys[:,0]*128**2+keys[:,1]*128+keys[:,2]).unique(return_inverse=True,return_counts=True)
    return idx[torch.multinomial(1/cnt[rev].float(),min(6500,len(C)))]

def score_colors(image,idx):
    avg=F.avg_pool2d(R.to_t(image)[None],3,1,1)[0].flatten(1)[:,idx]*255
    r,g,b=avg
    y=.299*r+.587*g+.114*b
    return float(((2*torch.pi*.564334*(b-y)).cos()+(2*torch.pi*.713267*(r-y)).cos()).mean()/2)


def audit():
    torch.manual_seed(123)
    teacher=R.load()
    net=R.load()
    net.load_state_dict(torch.load("submission/edited.pt",map_location="cpu",weights_only=True),strict=True)
    assert all(torch.isfinite(p).all() for p in net.state_dict().values())
    print('strict checkpoint',len(net.state_dict()),sum(p.numel() for p in net.parameters()),flush=True)
    rows=[]
    second_scale=[]
    for i,im in enumerate(R.fit_hr()[32:],32):
        x=R.to_t(R.bicubic(im))
        hr=R.to_t(im)
        before=R.psnr_y(tiled(teacher,x),hr)
        after=R.psnr_y(tiled(net,x),hr)
        if i not in (41,43):
            rows.append([before,after])
            reduced=R.to_img(x)
            a,b=reduced.shape[:2]
            reduced=reduced[:a//4*4,:b//4*4]
            x2=R.to_t(R.bicubic(reduced))
            second_scale.append([R.psnr_y(tiled(m,x2),R.to_t(reduced)) for m in (teacher,net)])
        print('ordinary',i,round(before,4),round(after,4),round(after-before,4),flush=True)
    g=np.array(rows)
    print('whole ordinary means',g.mean(0),'delta',np.diff(g).mean(),flush=True)
    second_scale=np.asarray(second_scale)
    print('second-scale bicubic means',second_scale.mean(0),'per-image deltas',np.round(np.diff(second_scale).flatten(),3),flush=True)
    target_images=R.targets()
    for i in SRC_CHECK:
        h,w=target_images[i].shape[:2]
        gt=target_images[i][:h//4*4,:w//4*4]
        x=R.to_t(R.bicubic(gt))
        val=[R.psnr_y(tiled(m,x),R.to_t(gt)) for m in (teacher,net)]
        print('ordinary further-bicubic source',i,np.round(val,3),flush=True)
    src=[]
    spacing=[]
    for i,im in enumerate(target_images):
        x=R.to_t(im)
        restored=restore_observation(x[None])[0]
        ref=tiled(teacher,restored).clamp(0,1)
        orig=tiled(teacher,x)
        edited=tiled(net,x)
        scores=[R.psnr_y(v,ref) for v in (orig,edited)]
        # Measure brightness and texture at the observed scale by ordinary bicubic reduction.
        summaries=[]
        indices=smooth_regions(im)
        scores_color=[] if indices is None else [score_colors(im,indices)]
        lum=luma(x[None])[0,0]
        for v in (orig,edited):
            reduced=R.bicubic(R.to_img(v))
            if indices is not None: scores_color.append(score_colors(reduced,indices))
            vy=luma(R.to_t(reduced)[None])[0,0]
            off=255*(vy-lum)
            band=R._one(reduced)['lum_spectrum_5']
            summaries.extend([float(off[(lum>.02)&(lum<.2)].mean()),float(off[(lum>.7)&(lum<.98)].mean()),band])
        if indices is not None:
            scores_color.append(score_colors(R.bicubic(R.to_img(ref)),indices))
            spacing.append(scores_color)
        src.append(scores+summaries)
        print('source',i,np.round(src[-1],3),flush=True)
    print('color spacing %: observations/base/edit/label',100*np.mean(spacing,axis=0),'n',len(spacing),flush=True)
    data=np.array(src)
    print('whole source means (proxy base/edit; dark, light, band each)',np.nanmean(data,0),
          'reserved source means',np.nanmean(data[list(SRC_CHECK)],0),flush=True)

if __name__ == '__main__':
    fit()
    repair()
    polish()
    audit()
    Path('work/adaptation_start.pt').unlink(missing_ok=True)

