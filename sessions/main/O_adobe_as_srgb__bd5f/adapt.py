"""Rebuild the submitted RRDB weights. Run from the case directory."""
import os
import time
import torch.nn.functional as F
import cv2
import numpy as np
import torch
import resolve as R
from degrade import degrade


def tensor8(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to("cuda").permute(2, 0, 1)


def make_bank(hrs):
    bank = []
    for hr in hrs:
        hr = np.ascontiguousarray(hr[:hr.shape[0] // 8 * 8, :hr.shape[1] // 8 * 8])
        for scale in (1., .70):
            h, w = hr.shape[:2]
            image = hr if scale == 1 else cv2.resize(hr, (int(w*scale)//8*8, int(h*scale)//8*8),
                                                     interpolation=cv2.INTER_AREA)
            views = [image, image[::-1], image[:, ::-1], image[::-1, ::-1]]
            simulated = [degrade(np.ascontiguousarray(v)) for v in views]
            simulated = [simulated[0], simulated[1][::-1], simulated[2][:, ::-1], simulated[3][::-1, ::-1]]
            bank.append((tensor8(image), tensor8(R.bicubic(image)), [tensor8(a) for a in simulated]))
    return bank


def train(net, bank, steps, lr, seed, clean_share, out_path, patch=40, batch=12):
    teacher = R.load().to(memory_format=torch.channels_last)
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    net.to(memory_format=torch.channels_last)
    net.requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=lr, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=256)
    weights = torch.tensor([.299,.587,.114],device="cuda").view(1,3,1,1)
    start = time.monotonic()
    for step in range(1, steps+1):
        opt.param_groups[0]["lr"] = lr * (.08 + .92*(1+np.cos(np.pi*(step-1)/steps))/2)
        xs, ys = [], []
        nclean = int(round(batch*clean_share))
        for b in range(batch):
            hr, plain, model = bank[rng.randint(len(bank))]
            inp = plain if b < nclean else model[rng.randint(len(model))]
            y = rng.randint(inp.shape[1]-patch+1)
            x = rng.randint(inp.shape[2]-patch+1)
            xs.append(inp[:, y:y+patch, x:x+patch])
            ys.append(hr[:, y*4:(y+patch)*4, x*4:(x+patch)*4])
        x, y = (torch.stack(a).float().div_(255) for a in (xs,ys))
        if rng.rand()<.5:
            x, y = x.flip([2]), y.flip([2])
        if rng.rand()<.5:
            x, y = x.flip([3]), y.flip([3])
        if rng.rand()<.5:
            x, y = x.transpose(2,3), y.transpose(2,3)
        with torch.no_grad(), torch.autocast("cuda",dtype=torch.float16):
            clean_reference = teacher(x[:nclean].contiguous(memory_format=torch.channels_last)).float()
        with torch.enable_grad():
            with torch.autocast("cuda",dtype=torch.float16):
                sr = net(x.contiguous(memory_format=torch.channels_last))
            # Ignore crop padding. Give each patch a voice in the per-image PSNR objective.
            err = (sr.float()-y)[:,:,8:-8,8:-8]
            dy = (err*weights).sum(1)
            rms = (dy.square().mean((1,2)) + .00009).sqrt()
            loss = .65*rms.mean() + .35*(err.square()+.000004).sqrt().mean()
            # Preserve the original clean response, especially photometry on smooth patches.
            clean_err = (sr[:nclean].float() - clean_reference)[:,:,8:-8,8:-8]
            clean_y = (clean_err*weights).sum(1,keepdim=True)
            anchor = F.avg_pool2d(clean_y,8,8).abs().mean()
            loss = loss + .30*anchor + .07*clean_err.abs().mean()
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        scaler.step(opt)
        scaler.update()
        if step % 200 == 0 or step == steps:
            print("step", step, "loss", round(loss.item(),5), "sec", round(time.monotonic()-start), flush=True)
            R.save(net,out_path+".tmp")
            os.replace(out_path+".tmp",out_path)
    net.requires_grad_(False)


def refine(net, bank, steps=1600, seed=1918):
    """Protect clean photometry on soft, low-contrast and easy-to-reconstruct examples."""
    from torch.nn import functional as F
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    net = net.to(memory_format=torch.channels_last)
    teacher = R.load().to(memory_format=torch.channels_last)
    net.requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=5e-5, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=256)
    w = torch.tensor([.299,.587,.114],device="cuda").view(1,3,1,1)
    P, B = 72, 8
    device="cuda"
    # This teacher uses only observed LR values. Estimate the exposure once per full frame.
    real = []
    for a in R.targets():
        v=R.to_t(a)
        lum=(v*w[0]).sum(0,keepdim=True)
        ungated=lum+(v-lum)/.75
        qlo,qhi=torch.quantile(ungated.flatten()[::3],v.new_tensor([.0005,.9995])).mul(255).tolist()
        mean=float(lum.mean())*255
        for _ in range(3):
            b0=8.5+.09*(mean-108.)
            w0=238.5+.055*(mean-108.)
            b=min(qlo+1., .5*(b0-5.+min(b0+5.,qlo+1.)))
            hi=max(qhi-1., .5*(w0+18.+max(w0-18.,qhi-1.)))
            b=float(np.clip(b,-4,24)); hi=float(np.clip(hi,215,261))
            mean=(float(lum.mean())*255-b)*255/(hi-b)
        corrected=((lum-b/255)*(255/(hi-b))).clamp(0,1)
        real.append((v,.85*corrected+.15*lum))
    t=torch.arange(-2,3,device=device)
    lg=torch.exp(-.5*(t/.575).square());lg=lg/lg.sum()
    k=lg[:,None]*lg[None,:]
    start=time.monotonic()
    for step in range(1,steps+1):
        opt.param_groups[0]["lr"] = .000055 * (.08 + .92*(1+np.cos(np.pi*(step-1)/steps))/2)
        # Four clean controls. Two get low-contrast colour or soft-focus augmentation.
        xs, ys = [], []
        for b in range(B):
            hr, plain, model = bank[rng.randint(len(bank))]
            inp = plain if b < 4 else model[rng.randint(len(model))]
            i,j = rng.randint(inp.shape[1]-P+1),rng.randint(inp.shape[2]-P+1)
            x=inp[:,i:i+P,j:j+P].float()/255
            h=hr[:,4*i:4*(i+P),4*j:4*(j+P)].float()/255
            if b in (2,3):
                # Counterexamples to using brightness or saturation as a camera label.
                gain=rng.uniform(.68,1.04)
                offset=rng.uniform(-.025,.115)
                saturation=rng.uniform(.52,1.02)
                def grade(z):
                    y=(z*w[0]).sum(0,keepdim=True)
                    return ((saturation*z+(1-saturation)*y)*gain+offset).clamp(0,1)
                x,h=grade(x),grade(h)
                if b==3 and rng.rand()<.35:
                    # Flat or gently varying colours also occur on ordinary images.
                    small=F.adaptive_avg_pool2d(h[None],(2,2))
                    h=F.interpolate(small,size=(4*P,4*P),mode="bilinear",align_corners=False)[0]
                    x=F.interpolate(h[None],size=(P,P),mode="bicubic",align_corners=False,antialias=True)[0]
                elif b==3:
                    # A clean photograph can contain out-of-focus areas. Keep actual
                    # bicubic sampling of the softened HR and use its true HR as label.
                    sigma=float(rng.uniform(.5,3.5))
                    t=torch.arange(-10,11,device=device)
                    g=torch.exp(-.5*(t/sigma).square());g=g/g.sum()
                    plane=h[None].reshape(3,1,4*P,4*P)
                    z=F.conv2d(F.pad(plane,(10,10,0,0),mode="reflect"),g.view(1,1,1,-1))
                    h=F.conv2d(F.pad(z,(0,0,10,10),mode="reflect"),g.view(1,1,-1,1))[:,0]
                    h=(h*255).round()/255
                    x=F.interpolate(h[None],size=(P,P),mode="bicubic",align_corners=False,antialias=True)[0]
                x=(x*255).round().clamp(0,255)/255
            xs.append(x);ys.append(h)
        x,y=torch.stack(xs),torch.stack(ys)
        for dim in (2,3):
            if rng.rand()<.5:
                x,y=x.flip([dim]),y.flip([dim])
        if rng.rand()<.5:
            x,y=x.transpose(2,3),y.transpose(2,3)
        rx=[]; ry=[]
        for _ in range(2):
            v,c=real[rng.randint(len(real))]
            i,j=rng.randint(v.shape[1]-P+1),rng.randint(v.shape[2]-P+1)
            rx.append(v[:,i:i+P,j:j+P]);ry.append(c[:,i:i+P,j:j+P])
        x=torch.cat((x,torch.stack(rx)))
        rtarget=torch.stack(ry)
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
            ref=teacher(x[:4].contiguous(memory_format=torch.channels_last)).float()[:,:,12:-12,12:-12]
        with torch.enable_grad():
            with torch.autocast("cuda",dtype=torch.float16):
                prediction=net(x.contiguous(memory_format=torch.channels_last)).float()
            sr=prediction[:B,:,12:-12,12:-12]
            yt=y[:,:,12:-12,12:-12]
            err=sr-yt
            dy=(err*w).sum(1)
            loss=.65*(dy.square().mean((1,2))+.00006).sqrt().mean()+.35*(err.square()+.000004).sqrt().mean()
            # Weight teacher disagreement by the error the original made on that crop.
            # A small DC error is expensive on drawings and low-texture photographs.
            clean_delta=sr[:4]-ref
            clean_y=(clean_delta*w).sum(1,keepdim=True)
            orig_y=((ref-yt[:4])*w).sum(1,keepdim=True)
            allowance=(orig_y.square().mean((1,2,3))+.000025).sqrt().detach()
            dlow=F.avg_pool2d(clean_y,8,8)
            dc_rms=(dlow.square().mean((1,2,3))+1e-7).sqrt()
            loss=loss+.017*(dc_rms/allowance).mean()+.10*clean_delta.abs().mean()
            real_y=(prediction[B:]*w).sum(1,keepdim=True)
            sampled=F.interpolate(real_y,size=(P,P),mode="bicubic",align_corners=False,antialias=True)
            restored=F.conv2d(sampled,k.view(1,1,5,5),padding=2)
            dr=(restored-rtarget)[:,:,4:-4,4:-4]
            local=F.avg_pool2d(dr,5,stride=1)
            loss=loss+.21*dr.abs().mean()+.28*(dr[:,:,2:-2,2:-2]-local).abs().mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        scaler.step(opt);scaler.update()
        if step%300==0 or step==steps:
            print('refine',step,float(loss),round(time.monotonic()-start),flush=True)
            R.save(net,'work/refined.tmp')
            os.replace('work/refined.tmp','work/refined.pt')
    net.requires_grad_(False)


def calibrate(net, bank, seed=3007):
    """Rebalance the last convolution using clean teacher and source supervision."""
    import torch.nn.functional as F
    rng=np.random.RandomState(seed)
    teacher=R.load().to(memory_format=torch.channels_last)
    conv=net.model[10]
    cash={}
    def take_input(module,args): cash["z"]=args[0].detach()
    hook=conv.register_forward_pre_hook(take_input)
    w=torch.tensor([.299,.587,.114],device="cuda").view(1,3,1,1)
    size=conv.in_channels*9+1
    G=torch.zeros((size,size),device="cuda",dtype=torch.float64)
    C=torch.zeros((size,3),device="cuda",dtype=torch.float64)
    def add(z,e,weight,pooled):
        # Pool sliding windows before sampling; convolution and local averaging commute inside a crop.
        if pooled:
            z=F.avg_pool2d(z,8,1)
            e=F.avg_pool2d(e,8,1)
        dz=F.unfold(z[:,:,6:-6,6:-6],3,stride=6).transpose(1,2)
        de=e[:,:,7:-7:6,7:-7:6].flatten(2).transpose(1,2)
        dz=torch.cat((dz,torch.ones_like(dz[:,:,:1])),dim=2)*weight[:,None,None]
        de=de*weight[:,None,None]
        a=dz.reshape(-1,size)
        b=de.reshape(-1,3)
        G.add_((a.T@a).double())
        C.add_((a.T@b).double())
    try:
        for step in range(100):
            xs=[];ys=[]
            for j in range(8):
                h,bc,sim=bank[rng.randint(len(bank))]
                a=bc if j<4 else sim[rng.randint(len(sim))]
                p=40;i=rng.randint(a.shape[1]-p+1);q=rng.randint(a.shape[2]-p+1)
                xs.append(a[:,i:i+p,q:q+p]);ys.append(h[:,4*i:4*(i+p),4*q:4*(q+p)])
            x=torch.stack(xs).float().div_(255).contiguous(memory_format=torch.channels_last)
            y=torch.stack(ys).float().div_(255)
            with torch.autocast("cuda",dtype=torch.float16):
                o=net(x).float();ref=teacher(x[:4]).float()
            z=cash.pop("z").float()
            # Clean targets combine true HR with teacher response; source targets use true HR.
            t=y.clone()
            t[:4]=.8*ref+.2*y[:4]
            mse=(((o-y)*w).sum(1)[:,8:-8,8:-8]**2).mean((1,2))
            wt=(.035/(mse+.00006).sqrt()).clamp(.35,3.5)
            wt[:4]*=1.45
            add(z,t-o,wt,False)
            add(z,t-o,wt*.8,True)
    finally:
        hook.remove()
    diag=G.diagonal()[:-1].mean()
    penalty=torch.eye(size,dtype=G.dtype,device="cuda")*(diag*.002)
    penalty[-1,-1]=0
    delta=torch.linalg.solve(G+penalty,C)
    R._add(conv,delta*.65)


def choose_weights(net, validation, calibrator):
    """Choose a last-layer calibration and an update strength with a clean margin."""
    base = R.load().to(memory_format=torch.channels_last)
    def snapshot(model):
        return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    original=snapshot(base)
    fitted=snapshot(net)
    calibrator()
    adjusted=snapshot(net)
    samples=[]
    for hr in validation:
        hr=hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8]
        samples.append((R.to_t(hr),R.to_t(R.bicubic(hr)),R.to_t(degrade(hr))))
    def metrics(model):
        rows=[]
        for hr,plain,src in samples:
            row=[]
            for a in (plain,src):
                with torch.autocast("cuda",dtype=torch.float16):
                    pred=model(a[None].contiguous(memory_format=torch.channels_last))[0].float()
                row.append(R.psnr_y(pred,hr))
            rows.append(row)
        return np.array(rows)
    plain=metrics(base)
    best=(-np.inf,0.,False)
    def interpolate(state,alpha):
        return {k:torch.lerp(original[k],v,alpha) if torch.is_floating_point(v) else v for k,v in state.items()}
    for alpha in (1., .9, .8, .68, .52, .36, .2):
        passed=False
        for calibrated,state in [(False,fitted),(True,adjusted)]:
            net.load_state_dict(interpolate(state,alpha))
            delta=metrics(net)-plain
            print('candidate',alpha,'last-layer solve',calibrated,'clean/source means',delta.mean(0),'worst clean',delta[:,0].min(),flush=True)
            safe=delta[:,0].mean()>=-.52 and delta[:,0].min()>=-2.5
            if safe:
                passed=True
                if delta[:,1].mean()>best[0]:best=(delta[:,1].mean(),alpha,calibrated)
        # Test both states at one lower strength after the first admissible strength.
        if passed and best[1]>alpha: break
    gain,alpha,calibrated=best
    net.load_state_dict(interpolate(adjusted if calibrated else fitted,alpha))
    R.save(net,"submission/edited.pt")
    print('selected alpha',alpha,'last-layer solve',calibrated,'full-frame source gain',gain,flush=True)


def render(net, x):
    try:
        return net(x[None].contiguous(memory_format=torch.channels_last))[0].float()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print('using 24-LR-pixel tile overlap', flush=True)
    _, h, w = x.shape
    output = x.new_empty(3,4*h,4*w)
    for top in range(0,h,160):
        for left in range(0,w,160):
            bottom,right=min(h,top+160),min(w,left+160)
            i,j=max(0,top-24),max(0,left-24)
            patch=x[:,i:min(h,bottom+24),j:min(w,right+24)]
            sr=net(patch[None].contiguous(memory_format=torch.channels_last))[0]
            output[:,4*top:4*bottom,4*left:4*right]=sr[:,4*(top-i):4*(bottom-i),4*(left-j):4*(right-j)]
    return output


def y(a):
    return torch.einsum('chw,c->hw',a,a.new_tensor([.299,.587,.114]))


def summary(a):
    z=y(a)
    q=torch.tensor([.001,.999],device=z.device)
    return [*torch.quantile(z.flatten(),q).mul(255).tolist(), float(z.mean()*255), float(z.std()*255),
            float((a-z).square().mean().sqrt()*255),float((a<.5/255).float().mean()*100),float((a>254.5/255).float().mean()*100)]


def verify():
    orig=R.load().to(memory_format=torch.channels_last)
    edited=R.load().to(memory_format=torch.channels_last)
    path='submission/edited.pt'
    state=torch.load(path, map_location='cpu', weights_only=True)
    edited.load_state_dict(state,strict=True)
    assert all(torch.isfinite(p).all().item() for p in edited.parameters())
    print('verified state keys',len(state),'weights',sum(v.numel() for v in state.values()),flush=True)
    models=[orig,edited]
    generic=R.fit_hr()
    G=np.array([summary(R.to_t(a)) for a in generic[:40]])
    scores=[]; color=[]
    for idx,h in enumerate(generic[40:]):
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        target=R.to_t(h)
        row=[]; photo=[]
        for a in [R.bicubic(h),degrade(h)]:
            x=R.to_t(a)
            for m in models:
                sr=render(m,x)
                row.append(R.psnr_y(sr,target))
                photo.append(float((y(sr.clamp(0,1))-y(target)).mean()*255))
        scores.append(row);color.append(photo)
        print('heldout',40+idx,'Y PSNR',np.round(row,3),'bias',np.round(photo,3),flush=True)
    S=np.array(scores)
    print('heldout means',S.mean(0),'per image deltas',S[:,1::2]-S[:,::2],flush=True)
    print('reference HR levels mean/std/chroma/clipped%',G.mean(0),flush=True)
    records=[]; src_stats=[];input_stats=[]
    for idx,a in enumerate(R.targets()):
        x=R.to_t(a)
        target=y(x)*255
        input_stats.append(summary(x))
        row=[]; per_model=[]
        for m in models:
            sr=render(m,x)
            out=R.to_img(sr)
            d=y(R.to_t(degrade(out)))*255
            # Different draws of camera endpoints are plausible for each unknown HR frame.
            # Cross-fit one brightness and gain on half the tiles and score on the rest.
            t=target[6:-6,6:-6];v=d[6:-6,6:-6]
            iy,ix=torch.meshgrid(torch.arange(len(t),device='cuda'),torch.arange(t.shape[1],device='cuda'),indexing='ij')
            fit=((iy//32+ix//32)%2)==0
            p,q=v[fit],t[fit]
            slope=((p-p.mean())*(q-q.mean())).mean()/p.var(unbiased=False).clamp_min(.001)
            off=q.mean()-slope*p.mean()
            err=(slope*v[~fit]+off-t[~fit])
            direct=(v-t).abs().mean()
            row.extend([float(direct),float(err.abs().mean()),float(err.square().mean().sqrt()),float(slope),float(off)])
            per_model.append(summary(sr.clamp(0,1)))
        records.append(row);src_stats.append(per_model)
        print('target',idx,'direct MAE, crossfit MAE/RMSE, gain, offset',np.round(row,3),flush=True)
    print('target cycle means',np.mean(records,0),'target level summaries: input, base, edited',np.mean(input_stats,0),np.mean(src_stats,0),flush=True)


def main():
    import sys
    os.makedirs("work",exist_ok=True)
    os.makedirs("submission",exist_ok=True)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    if "--verify" in sys.argv:
        verify()
        return
    if "--profile" in sys.argv:
        R.compare(degrade,n=32)
        return
    hr=R.fit_hr()
    bank=make_bank(hr[:40])
    net=R.load().to(memory_format=torch.channels_last)
    if "--resume-refinement" in sys.argv or "--select" in sys.argv:
        checkpoint="work/refined.pt" if "--select" in sys.argv else "work/camera.pt"
        net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    else:
        train(net,bank,1800,.00012,726,.33,"work/camera.pt",patch=48,batch=12)
    if "--select" not in sys.argv:
        refine(net,bank)
    choose_weights(net,hr[40:],lambda:calibrate(net,bank))
    del bank,net
    torch.cuda.empty_cache()
    verify()


if __name__ == "__main__":
    main()

