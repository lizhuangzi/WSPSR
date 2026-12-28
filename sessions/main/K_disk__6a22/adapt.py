import os
import numpy as np
import torch
import resolve as R
from degrade import degrade

def validation_cache(highs, original):
    validation = []
    for i, hr in enumerate(highs):
        h, w = hr.shape[:2]
        # Sample two regions per image. Align the origin with the degradation grid.
        for fy, fx in [(0.26,0.33), (0.71,0.67)]:
            n = min(96, h//4, w//4)//8*8
            y = int((h-4*n)*fy)//32*32
            x = int((w-4*n)*fx)//32*32
            target = np.ascontiguousarray(hr[y:y+n*4, x:x+n*4])
            rgb = R.to_t(target)
            pair = [R.to_t(s)[None] for s in (degrade(target), R.bicubic(target))]
            ref = [R.psnr_y(original(lr)[0], rgb, border=16) for lr in pair]
            validation.append((i, rgb, pair, ref))
    return validation

def validate(net, cache):
    values = []
    for i, rgb, pair, ref in cache:
        score = [R.psnr_y(net(lr)[0], rgb, border=16) for lr in pair]
        values.append(np.r_[score, ref])
    v = np.reshape(values, (-1, 2, 4)).mean(1)
    gains = v[:,:2] - v[:,2:]
    print("validation mean model / bicubic / original model / original bicubic",
          np.round(v.mean(0), 3), flush=True)
    print("per-image model gains", np.round(gains[:,0], 2), flush=True)
    print("per-image bicubic gains", np.round(gains[:,1], 2), flush=True)
    return gains

def real_crops(images, rng, size, count):
    crops=[]
    for _ in range(count):
        image=images[rng.integers(len(images))]
        h,w=image.shape[-2:]
        y,x=rng.integers(h-size+1),rng.integers(w-size+1)
        crop=image[:,y:y+size,x:x+size]
        if rng.integers(2):
            crop=crop.flip([1])
        if rng.integers(2):
            crop=crop.flip([2])
        if rng.integers(2):
            crop=crop.transpose(1,2)
        crops.append(crop)
    return torch.stack(crops)

def reproject_center(sr,k):
    # Valid convolutions produce LR positions 2..(n-3) for the 20-tap footprint.
    sr=sr.clamp(0,1)
    sr=torch.nn.functional.conv2d(sr,k.view(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3)
    return torch.nn.functional.conv2d(sr,k.view(1,1,-1,1).expand(3,1,-1,1),stride=(4,1),groups=3)

def real_loss(sr,lr,k):
    residual=(reproject_center(sr,k)-lr[:,:,2:-2,2:-2])[:,:,2:-2,2:-2]
    # Tolerate rounding and attenuate sensitivity to frequencies where the footprint is uncertain.
    low=torch.nn.functional.avg_pool2d(residual,3,stride=1)
    return .5*(residual.square()+.003**2).sqrt().mean()+.5*low.abs().mean()

def make_data(hrs):
    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to("cuda").permute(2,0,1)
    data=[]
    for hr in hrs:
        h,w=hr.shape[:2]
        hr=np.ascontiguousarray(hr[:h//8*8,:w//8*8])
        data.append(tuple(tensor(a) for a in (hr,degrade(hr),R.bicubic(hr))))
    return data

def make_batch(data, rng, patch, source_count, batch_size):
    xs, ys = [], []
    for j in range(batch_size):
        gt, model, clean = data[rng.integers(len(data))]
        source = model if j < source_count else clean
        h,w = source.shape[1:]
        y,x = rng.integers(h-patch+1),rng.integers(w-patch+1)
        a=source[:,y:y+patch,x:x+patch]
        b=gt[:,4*y:4*(y+patch),4*x:4*(x+patch)]
        xs.append(a)
        ys.append(b)
    x=torch.stack(xs).float().div_(255)
    y=torch.stack(ys).float().div_(255)
    if rng.integers(2):
        x,y=x.flip([3]),y.flip([3])
    if rng.integers(2):
        x,y=x.flip([2]),y.flip([2])
    if rng.integers(2):
        x,y=x.transpose(2,3),y.transpose(2,3)
    return x.contiguous(memory_format=torch.channels_last),y

def train(net, teacher, data, cache, stage, steps, rate, best, source_count=9, anchor=.20):
    import time
    rng=np.random.default_rng(81623+stage)
    for p in net.parameters():
        p.requires_grad_(True)
    params=list(net.parameters())
    opt=torch.optim.Adam(params,lr=rate,fused=True)
    average=[p.detach().clone() for p in params]
    patch = 64 if stage else 48
    supervised = 10 if stage else 12
    if stage:
        real_images=[R.to_t(im) for i,im in enumerate(R.targets()) if i%4]
        positions=torch.arange(20,device="cuda")-9.5
        kernel=(-.5*(positions/2.)**2).exp()
        kernel=kernel/kernel.sum()
    start=time.time()
    for step in range(1,steps+1):
        opt.param_groups[0]["lr"]=rate*(0.10+0.90*(1+np.cos(np.pi*(step-1)/steps))/2)
        x,y=make_batch(data,rng,patch,source_count,supervised)
        ref=teacher(x[source_count:])[:,:,12:-12,12:-12]
        if stage:
            observed=real_crops(real_images,rng,patch,2)
            x=torch.cat((x,observed)).contiguous(memory_format=torch.channels_last)
        with torch.enable_grad():
            pred=net(x)
            out=pred[:supervised,:,12:-12,12:-12]
            residual=out-y[:,:,12:-12,12:-12]
            luma=residual[:,0]*.299+residual[:,1]*.587+residual[:,2]*.114
            # Equalize the leverage of high- and low-texture patches in the luminance loss.
            rms=(luma.square().mean((1,2))+0.008**2).sqrt().mean()
            smooth_l1=(luma.square()+0.020**2).sqrt().mean()
            loss=.28*residual.abs().mean()+.42*rms+.30*smooth_l1+anchor*(out[source_count:]-ref).abs().mean()
            if stage:
                loss=loss+.16*real_loss(pred[supervised:],observed,kernel)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,.5)
        opt.step()
        torch._foreach_lerp_(average,params,1/min(step,48))
        if step in (64,steps) or step%400==0:
            current=[p.detach().clone() for p in params]
            torch._foreach_copy_(params,average)
            print("stage",stage,"step",step,"seconds",round(time.time()-start),flush=True)
            gains=validate(net,cache)
            clean=gains[:,1].mean()
            score=gains[:,0].mean()-4*max(0,-.48-clean)
            if score>best and clean>-.73:
                best=score
                R.save(net,"submission/edited.pt")
                print("saved score",round(best,4),flush=True)
            torch._foreach_copy_(params,current)
            del current
    return best

def calibrate_luminance(net, teacher, data, cache):
    """Fit one shared luminance update to the existing three final convolution rows."""
    rng=np.random.default_rng(61182)
    torch.backends.cuda.matmul.allow_tf32=False
    gen=torch.Generator(device="cuda").manual_seed(61182)
    conv=net.model[10]
    rows=conv.in_channels*9+1
    gram=[torch.zeros((rows,rows),device="cuda",dtype=torch.float64) for _ in range(2)]
    rhs=[torch.zeros((rows,1),device="cuda",dtype=torch.float64) for _ in range(2)]
    yweights=torch.tensor([.299,.587,.114],device="cuda")
    def luminance(x):
        return (x*yweights[None,:,None,None]).sum(1)
    captured=[]
    hook=conv.register_forward_pre_hook(lambda m,args: captured.append(args[0]))
    # Visit every training scene equally. Use the same crop for the two input domains.
    for _ in range(12):
        for first in range(0,len(data),4):
            xmod, xclean, targets=[],[],[]
            for gt,model,clean in data[first:first+4]:
                n=48
                h,w=clean.shape[-2:]
                y,x=rng.integers(h-n+1),rng.integers(w-n+1)
                xmod.append(model[:,y:y+n,x:x+n])
                xclean.append(clean[:,y:y+n,x:x+n])
                targets.append(gt[:,4*y:4*(y+n),4*x:4*(x+n)])
            b=len(targets)
            inputs=torch.stack(xmod+xclean).float().div_(255).contiguous(memory_format=torch.channels_last)
            gt=luminance(torch.stack(targets).float()/255)
            pred=luminance(net(inputs))
            original=luminance(teacher(inputs[b:]))
            err=torch.cat([gt,.7*gt+.3*original])-pred
            feature=captured.pop().unfold(2,3,1).unfold(3,3,1).permute(0,2,3,1,4,5)
            for domain,idx in enumerate((slice(0,b),slice(b,2*b))):
                resid=err[idx]
                weight=resid[:,12:-12,12:-12].square().mean((1,2)).sqrt().clamp(.015,.15).reciprocal()
                y=torch.randint(12,resid.shape[1]-12,(b,1200),device="cuda",generator=gen)
                x=torch.randint(12,resid.shape[2]-12,(b,1200),device="cuda",generator=gen)
                batch=torch.arange(b,device="cuda")[:,None]
                z=feature[idx][batch,y-1,x-1].reshape(b,1200,-1)
                z=torch.cat([z,torch.ones_like(z[:,:,:1])],2)
                z=(z*weight[:,None,None]).reshape(-1,rows)
                r=(resid[batch,y,x]*weight[:,None]).reshape(-1,1)
                gram[domain]+=(z.T@z).double()
                rhs[domain]+=(z.T@r).double()
    hook.remove()
    initial_w=conv.weight.clone()
    initial_b=conv.bias.clone()
    base=validate(net,cache)
    best=base[:,0].mean()-4*max(0,-.48-base[:,1].mean())+.01
    selected=None
    for share in (.04,.20):
        g=(1-share)*gram[0]+share*gram[1]
        r=(1-share)*rhs[0]+share*rhs[1]
        for penalty in (.0003,.003):
            d=R._solve(g,r,penalty).flatten().float()
            for scale in (.5,1.):
                conv.weight.copy_(initial_w+scale*d[:-1].reshape(1,-1,3,3))
                conv.bias.copy_(initial_b+scale*d[-1])
                gains=validate(net,cache)
                clean=gains[:,1].mean()
                score=gains[:,0].mean()-4*max(0,-.48-clean)
                if score>best+.002 and clean>-.65:
                    best=score
                    selected=(share,penalty,scale,d)
    conv.weight.copy_(initial_w)
    conv.bias.copy_(initial_b)
    if selected is not None:
        share,penalty,scale,d=selected
        conv.weight.add_(scale*d[:-1].reshape(1,-1,3,3))
        conv.bias.add_(scale*d[-1])
        R.save(net,"submission/edited.pt")
        print("selected luminance readout",share,penalty,scale,"score",best,flush=True)
    else:
        print("kept pre-calibration weights",flush=True)
    return selected is not None

def gamut(images):
    rows=[]
    for im in images:
        c=R.to_t(im)*255
        band=[]
        for ch in range(3):
            others=torch.cat((c[:ch],c[ch+1:]),0)
            for mask in (c[ch]<1,c[ch]>254):
                values=(others.amax(0) if len(band)%2==0 else (255-others.amin(0)))[mask]
                band.append(float(values.max()) if values.numel() else 0.)
        rows.append(band)
    print("largest color excursions on cube faces",np.round(np.max(rows,axis=0),1),flush=True)

def tiled_image(net, image, tile=192, halo=24):
    lr = R.to_t(image)[None]
    height, width = lr.shape[-2:]
    out = np.empty((height*4,width*4,3),dtype=np.uint8)
    for top in range(0,height,tile):
        bottom=min(height,top+tile)
        for left in range(0,width,tile):
            right=min(width,left+tile)
            y0, y1=max(0,top-halo),min(height,bottom+halo)
            x0, x1=max(0,left-halo),min(width,right+halo)
            crop=lr[:,:,y0:y1,x0:x1].contiguous(memory_format=torch.channels_last)
            patch=net(crop)[0,:,4*(top-y0):4*(bottom-y0),4*(left-x0):4*(right-x0)]
            out[4*top:4*bottom,4*left:4*right]=R.to_img(patch)
    return out

def final_checks(model, teacher, hrs):
    scores = []
    for hr in hrs:
        h,w = hr.shape[:2]
        hr = np.ascontiguousarray(hr[:h//8*8,:w//8*8])
        gt=R.to_t(hr)
        pair=[degrade(hr),R.bicubic(hr)]
        scores.append([R.psnr_y(R.to_t(tiled_image(n,a)),gt) for n in (teacher,model) for a in pair])
    v=np.array(scores)
    print('full-image means original model, original bicubic, edit model, edit bicubic',
          np.round(v.mean(0),3),flush=True)
    print('full-image PSNR changes per scene',np.round(v[:,2:]-v[:,:2],3),flush=True)
    def metrics(sr,lr):
        down=R.to_t(degrade(sr))
        y=lambda x: x[0]*.299+x[1]*.587+x[2]*.114
        err=(y(down)-y(R.to_t(lr)))[4:-4,4:-4]*255
        pred=y(R.to_t(sr))*255
        energy=(pred[2:,1:-1]+pred[:-2,1:-1]+pred[1:-1,2:]+pred[1:-1,:-2]-4*pred[1:-1,1:-1]).abs().mean()
        return [float(err.square().mean().sqrt()),float(err.mean()),float(energy)]
    vals=[]
    for img in R.targets():
        vals.append([metrics(tiled_image(n,img),img) for n in (teacher,model)])
    vals=np.array(vals)
    print('20 target means closure RMS, signed bias, HR mean abs Laplacian',
          np.round(vals.mean(0),3),flush=True)
    print('target per-scene closure changes',np.round(vals[:,1,0]-vals[:,0,0],3),flush=True)
    print('every fourth target, mean closure original / edit',np.round(vals[::4,:,0].mean(0),3),flush=True)
    print('checkpoint keys/shapes verified', all(p.shape==teacher.state_dict()[k].shape for k,p in model.state_dict().items())
          and set(model.state_dict())==set(teacher.state_dict()),flush=True)

def run_stage(args):
    torch.manual_seed(81623+args.stage)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    os.makedirs("submission",exist_ok=True)
    teacher=R.load().to(memory_format=torch.channels_last)
    net=R.load().to(memory_format=torch.channels_last)
    hrs=R.fit_hr()
    if args.checks_only or args.stage:
        net.load_state_dict(torch.load("submission/edited.pt",map_location="cuda",weights_only=True),strict=True)
    if args.stage==2 and not args.checks_only:
        cache=validation_cache(hrs[38:],teacher)
        data=make_data(hrs[:38])
        R.save(net,"work/before_readout.pt")
        changed=calibrate_luminance(net,teacher,data,cache)
        del data,cache
        if not changed:
            return
        net.load_state_dict(torch.load("submission/edited.pt",map_location="cuda",weights_only=True),strict=True)
    elif not args.checks_only:
        cache=validation_cache(hrs[38:],teacher)
        if args.stage == 0:
            best=0.
            R.compare(degrade,n=30)
            gamut(R.targets())
        else:
            gains=validate(net,cache)
            best=gains[:,0].mean()-4*max(0,-.48-gains[:,1].mean())
            R.save(net,"work/before_refinement.pt")
        data=make_data(hrs[:38])
        if args.stage == 0:
            train(net,teacher,data,cache,0,2400,.00012,best)
        else:
            train(net,teacher,data,cache,1,2000,.000055,best,source_count=8,anchor=.16)
        del data,cache
        net.load_state_dict(torch.load("submission/edited.pt",map_location="cuda",weights_only=True),strict=True)
    final_checks(net,teacher,hrs[38:])

def main():
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser(description="Run one GPU-budget-sized stage of the source adaptation.")
    parser.add_argument("--stage",type=int,choices=(0,1,2),help="Explicit stage. By default resume the next stage.")
    parser.add_argument("--checks-only",action="store_true")
    args=parser.parse_args()
    marker=Path("work/adapt.next")
    if args.stage is None:
        stage=int(marker.read_text()) if marker.exists() else 0
        args.checks_only=args.checks_only or stage>=3
        args.stage=min(stage,2)
    run_stage(args)
    if not args.checks_only:
        temporary=marker.with_suffix(".tmp")
        temporary.write_text(str(args.stage+1))
        temporary.replace(marker)

if __name__ == "__main__":
    main()
