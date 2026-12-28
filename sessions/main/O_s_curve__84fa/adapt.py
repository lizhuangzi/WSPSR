import os
import time
import numpy as np
import torch
import resolve as R
from degrade import degrade

import torch.nn.functional as F

def warmup_lr(hr, tone=False):
    # Integrate a Gaussian optical blur and the antialiased cubic resize into
    # one separable sampling kernel, centred between the two middle HR pixels.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.as_tensor(np.ascontiguousarray(hr), device=device).permute(2, 0, 1)[None].float()
    sigma = 1.85
    u = torch.arange(-7, 8, device=device, dtype=torch.float32)
    g = (-0.5 * (u/sigma).square()).exp()
    g /= g.sum()
    r = (torch.arange(-7.5, 8., device=device)/4).abs()
    cubic = torch.where(r <= 1, 1.5*r**3-2.5*r**2+1, -.5*r**3+2.5*r**2-4*r+2)
    cubic /= cubic.sum()
    k = F.conv1d(cubic.view(1,1,-1), g.view(1,1,-1), padding=14).flatten()
    pad = (k.numel()-4)//2
    # Symmetric extension also handles inputs smaller than the filter.
    def reflected(n):
        idx = torch.arange(-pad,n+pad,device=device).remainder(2*n)
        return torch.minimum(idx,2*n-1-idx)
    x = F.conv2d(x.index_select(3,reflected(x.shape[3])),k.view(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3)
    x = F.conv2d(x.index_select(2,reflected(x.shape[2])),k.view(1,1,-1,1).expand(3,1,-1,1),stride=(4,1),groups=3)
    if tone:
        v=(x/255).clamp(0,1)
        x=255*(v.square()*(3-2*v))
    return x[0].round().clamp(0,255).permute(1,2,0).byte().cpu().numpy()


def device_image(im):
    return torch.from_numpy(np.ascontiguousarray(im)).to('cuda').permute(2,0,1)

def pairs(stage):
    forward = [warmup_lr, warmup_lr, lambda im: warmup_lr(im,tone=True), degrade][min(stage,3)]
    train, val = [], []
    for i,hr in enumerate(R.fit_hr()):
        hr=np.ascontiguousarray(hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8])
        item=tuple(device_image(im) for im in (hr,forward(hr),R.bicubic(hr)))
        (val if i%5==4 else train).append(item)
    return train,val

def holdout(net, data):
    results = []
    for hr, src, bic in data:
        err = [[], []]
        for cy,cx in [(0.27,0.32),(0.53,0.72),(0.78,0.41)]:
            ph, pw = min(96,src.shape[1]), min(96,src.shape[2])
            y,x = round((src.shape[1]-ph)*cy),round((src.shape[2]-pw)*cx)
            X = torch.stack([im[:,y:y+ph,x:x+pw] for im in (src,bic)]).float()/255
            truth = hr[:,4*y:4*(y+ph),4*x:4*(x+pw)].float()/255
            with torch.autocast('cuda',enabled=False):
                outs=net(X.contiguous(memory_format=torch.channels_last)).float()
            for j in range(2):
                score=R.psnr_y(outs[j],truth,border=12)
                err[j].append(10**(-score/10))
        results.append(-10*np.log10(np.mean(err,axis=1)))
    return np.array(results)

def batch(train, rng, patch, batch_size, ordinary_fraction):
    xs,ys=[],[]
    for b in range(batch_size):
        hr,src,bic=train[rng.randint(len(train))]
        im=bic if rng.rand()<ordinary_fraction else src
        y=rng.randint(im.shape[1]-patch+1)
        x=rng.randint(im.shape[2]-patch+1)
        low=im[:,y:y+patch,x:x+patch]
        high=hr[:,4*y:4*(y+patch),4*x:4*(x+patch)]
        if rng.rand()<.5: low,high=low.flip((1,)),high.flip((1,))
        if rng.rand()<.5: low,high=low.flip((2,)),high.flip((2,))
        if rng.rand()<.5: low,high=low.transpose(1,2),high.transpose(1,2)
        xs.append(low)
        ys.append(high)
    return [torch.stack(a).to(dtype=torch.float32,memory_format=torch.channels_last).div_(255) for a in (xs,ys)]

CHECKS={40,200,500,900,1500,2200,3000,3900,4700}
LIMIT=-.65
CONFIGS=[(1500,1.6e-4,.28,40,10),(4400,1.3e-4,.30,48,10),(3800,1.4e-4,.52,56,10),(5400,9e-5,.38,64,9),(2500,4.5e-5,.40,64,9)]
def fit(net,train,val,base,stage,config,best):
    steps,peak,fraction,patch,bs=config
    rng=np.random.RandomState(1541+stage)
    params=list(net.parameters())
    for p in params: p.requires_grad_(True)
    avg=[p.detach().clone() for p in params]
    start_params=[p.detach().clone() for p in params] if stage>=2 else []
    opt=torch.optim.Adam(params,lr=peak,fused=True)
    luma=torch.tensor([.299,.587,.114],device='cuda').view(1,3,1,1)
    t0=time.time()
    for step in range(1,steps+1):
        phase=(step-1)/steps
        opt.param_groups[0]['lr']=peak*min(1,step/32)*(.08+.92*(.5+.5*np.cos(np.pi*phase)))
        X,Y=batch(train,rng,patch,bs,fraction)
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            pred=net(X).float()
            d=(pred-Y)[:,:,8:-8,8:-8]
            dy=(d*luma).sum(1)
            rms=(dy.square().mean((1,2))+1e-5).sqrt()
            if stage>=4:
                weight=(.04/(rms.detach()+.018)).clamp(.4,1.8)
                loss=(weight*(.60*rms+.40*d.abs().mean((1,2,3)))).mean()
            else:
                loss=.55*rms.mean()+.45*d.abs().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        if step%5==0:
            torch._foreach_lerp_(avg,params,min(1.,max(.06,5/step)))
        if step%100==0: print('step',step,'sec',round(time.time()-t0,1),flush=True)
        if (step in CHECKS and (stage>=2 or step<=3000)) or step==steps:
            for p,a in zip(params,avg): p.data,a.data=a.data,p.data
            scores=holdout(net,val)
            delta=scores-base
            m=delta.mean(0)
            print('validation',stage,step,'delta',np.round(m,3),'each',np.round(delta.T,2).tolist(),flush=True)
            quality=float(m[0])
            if stage>=3:
                error=real_error(net)
                quality-=.14*error
                print('held-out target RMS',round(error,3),'selection score',round(quality,3),flush=True)
            if m[1]>=LIMIT and quality>best:
                R.save(net,'submission/edited.pt')
                best=quality
                print('saved',best,flush=True)
            if stage >= 2:
                # Small weight interpolations give an ordinary-input fallback
                # while the domain-dependent tone adjustment is still learning.
                if m[1]<LIMIT:
                    ema_copy=[p.detach().clone() for p in params]
                    for alpha in [.80,.55,.35]:
                        for p,old,end in zip(params,start_params,ema_copy):
                            torch.lerp(old,end,alpha,out=p)
                        trial=holdout(net,val)-base
                        gain,normal=trial.mean(0)
                        print('interpolation',alpha,round(gain,3),round(normal,3),flush=True)
                        if stage>=3: gain-=.14*real_error(net)
                        if normal>=LIMIT and gain>best:
                            best=float(gain)
                            R.save(net,'submission/edited.pt')
                            break
                    for p,end in zip(params,ema_copy): p.copy_(end)
                if step>=200:
                    if m[1]<-.60: fraction=min(.80,fraction+.06)
                    if m[1]>-.25: fraction=max(.28,fraction-.04)
            for p,a in zip(params,avg): p.data,a.data=a.data,p.data
    return best

def target_check(net):
    before=R.load().to(memory_format=torch.channels_last)
    rows=[]
    for im in R.targets():
        h,w=im.shape[:2]
        ph,pw=min(h,128),min(w,128)
        y,x=(h-ph)//2,(w-pw)//2
        lr=im[y:y+ph,x:x+pw]
        X=R.to_t(lr)[None].contiguous(memory_format=torch.channels_last)
        def output(m):
            return R.to_img(m(X)[0].float().clamp(0,1))
        orig,edited=output(before),output(net)
        def yerr(a,b):
            v=(R.to_t(a)-R.to_t(b))*255
            return (.299*v[0]+.587*v[1]+.114*v[2])[4:-4,4:-4]
        row=[]
        for hr in (orig,edited):
            err=yerr(degrade(hr),lr)
            row.extend([float(err.mean()),float(err.square().mean().sqrt())])
        change=yerr(edited,orig)
        row.extend([float(change.mean()),float(change.square().mean().sqrt())])
        rows.append(row)
    print('target mean [old bias, old rms, new bias, new rms, shift, change rms]',np.mean(rows,axis=0).round(3),flush=True)
    print('target old/new rms per image',np.array(rows)[:,[1,3]].round(2).tolist(),flush=True)

def real_error(net):
    errors=[]
    for i,im in enumerate(R.targets()):
        if i not in (2,9,13,17): continue
        for cy,cx in [(.5,.5),(.25,.7),(.73,.28)]:
            h,w=im.shape[:2]
            y,x=round((h-96)*cy),round((w-96)*cx)
            patch=im[y:y+96,x:x+96]
            pred=net(R.to_t(patch)[None].contiguous(memory_format=torch.channels_last))[0]
            d=(R.to_t(degrade(R.to_img(pred)))-R.to_t(patch))*255
            yerr=.299*d[0]+.587*d[1]+.114*d[2]
            errors.append(float(yerr[4:-4,4:-4].square().mean().sqrt()))
    return np.mean(errors)

def additional_pairs():
    rng=np.random.RandomState(608)
    rows=[]
    for i,hr in enumerate(R.fit_hr()):
        if i%5==4: continue
        scale=rng.uniform(.72,.97)
        size=tuple(int(n*scale)//8*8 for n in hr.shape[:2])
        x=F.interpolate(R.to_t(hr)[None],size=size,mode='bicubic',align_corners=False,antialias=True)[0]
        x=x.clamp(0,1).pow(float(np.exp(rng.uniform(-.22,.22))))*rng.uniform(.94,1.06)
        high=R.to_img(x)
        rows.append(tuple(device_image(z) for z in (high,degrade(high),R.bicubic(high))))
    return rows

def tiled(net,im):
    x=R.to_t(im)[None]
    _,_,h,w=x.shape
    out=torch.empty((3,4*h,4*w),device='cuda')
    for y in range(0,h,192):
        for col in range(0,w,192):
            bottom,right=min(y+192,h),min(col+192,w)
            a,b=max(0,y-24),max(0,col-24)
            region=x[:,:,a:min(h,bottom+24),b:min(w,right+24)]
            block=net(region.contiguous(memory_format=torch.channels_last))[0]
            out[:,4*y:4*bottom,4*col:4*right]=block[:,4*(y-a):4*(bottom-a),4*(col-b):4*(right-b)]
    return out


def teacher_pairs():
    teacher=R.load().to(memory_format=torch.channels_last)
    teacher.load_state_dict(torch.load('work/blur_checkpoint.pt',map_location='cpu',weights_only=True))
    out=[]
    def inverse(x):
        low,high=torch.zeros_like(x),torch.ones_like(x)
        for _ in range(16):
            mid=(low+high)/2
            value=.5*(mid.square()*(3-2*mid)+.5*(1-torch.cos(torch.pi*mid)))
            low,high=torch.where(value<x,mid,low),torch.where(value>=x,mid,high)
        return (low+high)/2
    for i,lr in enumerate(R.targets()):
        if i in (2,9,13,17): continue
        x=R.to_t(lr)
        lo=inverse(x-.5/255)
        hi=inverse(x+.5/255)
        linear=R.to_img((hi+lo)*.5)
        pred=.5*(tiled(teacher,linear)+tiled(teacher,np.ascontiguousarray(linear.transpose(1,0,2))).transpose(1,2))
        prior=pred.clamp(0,1)
        corrected=prior
        for _ in range(6):
            estimate=inverse(R.to_t(degrade(R.to_img(corrected))))
            diff=(estimate.clamp(min=lo,max=hi)-estimate).clamp(-16/255,16/255)
            lifted=F.interpolate(diff[None],scale_factor=4,mode='bicubic',align_corners=False)[0]
            corrected=(corrected+.8*lifted).clamp(0,1)
        hr=R.to_img(.8*corrected+.2*prior)
        out.append(tuple(device_image(z) for z in (hr,lr,R.bicubic(hr))))
    return out

def main(stage=0):
    torch.set_num_threads(1)
    torch.manual_seed(733)
    net=R.load().to(memory_format=torch.channels_last)
    train,val=pairs(stage)
    base=holdout(net,val)
    print('base PSNR',base.mean(0).round(3),'stage',stage,flush=True)
    best=-1e6
    if stage:
        net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
        best=(holdout(net,val)-base).mean(0)[0]
    if stage==2:
        R.save(net,'work/blur_checkpoint.pt')
    if stage>=3:
        best-=.14*real_error(net)
        train.extend(additional_pairs())
        train.extend(teacher_pairs())
    if stage==4:
        R.save(net,'work/before_final.pt')
        train.extend(contrast_pairs())
    best=fit(net,train,val,base,stage,CONFIGS[stage],best)
    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    target_check(net)

def contrast_pairs():
    # Match overall tone across domains. The spatial evidence must still
    # distinguish ordinary examples from the fitted source.
    rows=[]
    for i,im in enumerate(R.fit_hr()):
        if i%5==4: continue
        im=im[:im.shape[0]//8*8,:im.shape[1]//8*8]
        v=R.to_t(im)
        if i%2==0:
            v=.5*v.square()*(3-2*v)+.25*(1-torch.cos(torch.pi*v))
        else:
            v=.5-torch.sin(torch.asin(1-2*v)/3)
        high=R.to_img(v)
        rows.append(tuple(device_image(z) for z in (high,degrade(high),R.bicubic(high))))
    return rows

def full_check(net):
    before=R.load().to(memory_format=torch.channels_last)
    rows=[]
    for i,hr in enumerate(R.fit_hr()):
        if i%5!=4: continue
        hr=np.ascontiguousarray(hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8])
        Y=R.to_t(hr)
        row=[]
        for lr in [degrade(hr),R.bicubic(hr)]:
            for m in [before,net]:
                row.append(R.psnr_y(tiled(m,lr),Y))
        rows.append(row)
        print('full',i,np.round(row,3),flush=True)
    scores=np.array(rows)
    print('full mean',scores.mean(0).round(3),'delta',np.mean(scores[:,1::2]-scores[:,::2],0).round(3),flush=True)
    return scores

def complete_targets(net):
    original=R.load().to(memory_format=torch.channels_last)
    rows=[]
    for im in R.targets():
        x=R.to_t(im)
        row=[]
        for m in (original,net):
            encoded=degrade(R.to_img(tiled(m,im)))
            d=(R.to_t(encoded)-x)*255
            y=(.299*d[0]+.587*d[1]+.114*d[2])[4:-4,4:-4]
            row.extend([float(y.square().mean().sqrt()),float(y.mean())])
        rows.append(row)
    rows=np.array(rows)
    print('complete real input [rms,bias] original and final',rows.mean(0).round(3),flush=True)
    print('complete real per-image RMS',rows[:,[0,2]].round(2).tolist(),'reserved mean',rows[[2,9,13,17]].mean(0).round(3),flush=True)

def refine_readout():
    net=R.load().to(memory_format=torch.channels_last)
    train,val=pairs(3)
    base=holdout(net,val)
    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    regular=train+additional_pairs()
    real=teacher_pairs()
    last=net.model[10]
    original_w=last.weight.detach().clone()
    original_b=last.bias.detach().clone()
    gram=[R._new(last.in_channels,last.out_channels) for _ in range(3)]
    counts=[0,0,0]
    capture=[]
    hook=last.register_forward_pre_hook(lambda module,args: capture.append(args[0]))
    rng=np.random.RandomState(473)
    luma=torch.tensor([.299,.587,.114],device='cuda')[None]
    for step in range(600):
        domain=(0,1,0,1,2)[step%5]
        pool=real if domain==2 else regular
        high,special,ordinary=pool[rng.randint(len(pool))]
        low=ordinary if domain==1 else special
        p=48
        y,x=rng.randint(low.shape[1]-p+1),rng.randint(low.shape[2]-p+1)
        X=low[:,y:y+p,x:x+p][None].float()/255
        Y=high[:,4*y:4*(y+p),4*x:4*(x+p)].float()/255
        pred=net(X.contiguous(memory_format=torch.channels_last))[0]
        feat=capture.pop()
        iy,ix=8+rng.randint(4),8+rng.randint(4)
        # Align each feature neighbourhood with the output at its centre.
        patch=feat[:,:,iy-1:-8,ix-1:-8]
        Z=F.unfold(patch,3,stride=4)[0].T.contiguous()
        ny=(patch.shape[2]-3)//4+1
        nx=(patch.shape[3]-3)//4+1
        D=(Y-pred)[:,iy:iy+4*ny:4,ix:ix+4*nx:4].reshape(3,-1).T
        w=float(((D*luma).sum(1).square().mean()+(.012**2)).pow(-.65))
        Z=torch.cat((Z,torch.ones(len(Z),1,device='cuda')),1)
        G,B=gram[domain]
        G.add_((Z.T@Z).double(),alpha=w)
        B.add_((Z.T@D).double(),alpha=w)
        mu=Z.mean(0)
        G.add_(torch.outer(mu,mu).double(),alpha=.25*w*len(Z))
        B.add_(torch.outer(mu,D.mean(0)).double(),alpha=.25*w*len(Z))
        counts[domain]+=len(Z)
    hook.remove()
    for (G,B),n in zip(gram,counts):
        G.div_(n)
        B.div_(n)
    delta=(holdout(net,val)-base).mean(0)
    rms=real_error(net)
    best=float(delta[0]-.14*rms)
    print('readout start',delta.round(3),round(rms,3),flush=True)
    chosen=None
    for bic in (.65,1.65):
        G=gram[0][0]+bic*gram[1][0]+.24*gram[2][0]
        B=gram[0][1]+bic*gram[1][1]+.24*gram[2][1]
        for ridge in (.002,.02):
            sol=R._solve(G,B,ridge)
            for fraction in (.5,1.):
                last.weight.copy_(original_w)
                last.bias.copy_(original_b)
                R._add(last,sol*fraction)
                change=holdout(net,val)-base
                gain,normal=change.mean(0)
                error=real_error(net)
                score=gain-.14*error
                print('readout',bic,ridge,fraction,np.round([gain,normal,error,score],3),flush=True)
                if normal>=LIMIT and score>best+.006:
                    best=score
                    chosen=(bic,ridge,fraction)
                    R.save(net,'submission/edited.pt')
    print('selected readout',chosen,flush=True)
    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    target_check(net)
    scores=full_check(net)
    if (scores[:,3]-scores[:,2]).mean()<-.80:
        net.load_state_dict(torch.load('work/before_final.pt',map_location='cpu',weights_only=True))
        R.save(net,'submission/edited.pt')
        print('restored the pre-final checkpoint under the full-image guard',flush=True)
        full_check(net)
    complete_targets(net)
    saved=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    network=R.load().state_dict()
    assert list(saved)==list(network)
    assert all(t.shape==network[k].shape and t.dtype==network[k].dtype and torch.isfinite(t).all() for k,t in saved.items())
    test=R.fit_hr(1)[0][:8,:8]
    small=degrade(test)
    assert small.shape==(2,2,3) and small.dtype==np.uint8 and np.array_equal(small,degrade(test))
    print('verified',len(saved),'tensors',sum(t.numel() for t in saved.values()),'parameters and buffers',os.path.getsize('submission/edited.pt'),'bytes',flush=True)

if __name__=='__main__':
    # Use separate relay calls so each stage stays below the job time limit.
    from pathlib import Path
    import shutil
    marker=Path('work/adapt_stage.txt')
    stage=int(marker.read_text()) if marker.exists() else 0
    if stage<=len(CONFIGS):
        checkpoint=Path('submission/edited.pt')
        incoming=Path(f'work/input_stage_{stage}.pt')
        if stage:
            if incoming.exists():
                shutil.copyfile(incoming,checkpoint)
            else:
                temporary=incoming.with_suffix('.tmp')
                shutil.copyfile(checkpoint,temporary)
                temporary.replace(incoming)
        if stage<len(CONFIGS):
            main(stage)
        else:
            refine_readout()
        temporary=marker.with_suffix('.tmp')
        temporary.write_text(str(stage+1))
        temporary.replace(marker)
        if incoming.exists():
            incoming.unlink()
    else:
        print('All training and verification stages have completed.')

