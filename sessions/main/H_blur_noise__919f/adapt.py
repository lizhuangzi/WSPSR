import argparse
import copy
import time
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade, _observe


STAGES = [(2600, 0.00012, 4, (1., .78), 7321),
          (4200, 0.00009, 3, (1., .87, .67), 7322)]

def evaluate(net, validation, positions=(0.17, 0.52, 0.83)):
    scores = []
    for hr, source, ordinary in validation:
        by_patch = []
        for f in positions:
            h, w = ordinary.shape[:2]
            ph, pw = min(h, 96), min(w, 96)
            top, left = int((h-ph)*f), int((w-pw)*(1-f))
            ref = R.to_t(hr[4*top:4*(top+ph), 4*left:4*(left+pw)])
            result = []
            for im in (source, ordinary):
                tile = R.to_t(im[top:top+ph, left:left+pw])
                pred = net(tile[None])[0]
                result.append(R.psnr_y(pred, ref, border=24))
            by_patch.append(result)
        scores.append(np.mean(by_patch, axis=0))
    return np.array(scores)

def real_checks(net, targets):
    # Estimate risk for the noiseless LR mean via Monte Carlo SURE.
    rows = []
    g = torch.Generator(device='cuda').manual_seed(902)
    for im in targets:
        h,w = im.shape[:2]
        i,j = max(0,(h-128)//2), max(0,(w-128)//2)
        x = R.to_t(im[i:i+128,j:j+128])[None]*255
        def predict(a):
            return _observe((net(a/255)*255).clamp(0,255))
        z = torch.randn(x.shape,device=x.device,generator=g)
        mu = predict(x)
        # Symmetric difference using common probes for all checkpoints.
        derivative = (predict(x+0.5*z)-predict(x-0.5*z))
        mid = (x>21)&(x<234)
        mid[:,:,:8,:]=False
        mid[:,:,-8:,:]=False
        mid[:,:,:,:8]=False
        mid[:,:,:,-8:]=False
        diff=mu-x
        risk=(diff.square()+98*z*derivative-49)[mid].mean()
        rows.append([float(risk),float(diff[mid].square().mean().sqrt()),float(diff[mid].mean())])
    return np.array(rows)


def make_bank(hrs, scales):
    bank=[]
    for h in hrs:
        for scale in scales:
            if scale != 1.0:
                dims = tuple(int(n*scale)//8*8 for n in h.shape[:2])
                if min(dims)<256:
                    continue
                res = F.interpolate(R.to_t(h)[None],size=dims,mode='bicubic',
                                    align_corners=False,antialias=True)
                ref = R.to_img(res[0])
            else:
                ref = h
            x = torch.from_numpy(ref).to('cuda').permute(2,0,1)
            mu = _observe(x[None].float())[0].half()
            b = torch.from_numpy(R.bicubic(ref)).to('cuda').permute(2,0,1)
            bank.append((x,mu,b))
    return bank

def draw(bank, rng, n, size, clean, indices=None):
    xs, ys = [], []
    for j in range(n):
        index=int(rng.integers(len(bank)))
        hr, source, ordinary=bank[index]
        if indices is not None:
            indices.append(index)
        lr=ordinary if j<clean else source
        i,k=[int(rng.integers(length-size+1)) for length in lr.shape[-2:]]
        xs.append(lr[:,i:i+size,k:k+size])
        ys.append(hr[:,4*i:4*(i+size),4*k:4*(k+size)])
    x=torch.stack(xs).float()
    y=torch.stack(ys).float().div_(255)
    x[clean:].add_(torch.randn_like(x[clean:]),alpha=7).round_().clamp_(0,255)
    for dim in (2,3):
        if rng.integers(2):
            x,y=x.flip((dim,)),y.flip((dim,))
    if rng.integers(2):
        x,y=x.transpose(2,3),y.transpose(2,3)
    return x.div_(255).contiguous(memory_format=torch.channels_last), y


def optimize(net, teacher, bank, steps, rate, clean, seed, checkpoint, size=48, batch=12, scene_errors=None):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net.to(memory_format=torch.channels_last)
    teacher.to(memory_format=torch.channels_last)
    ema=copy.deepcopy(net)
    params=list(net.parameters())
    ema_params=list(ema.parameters())
    for p in params:
        p.requires_grad_(True)
    optim=torch.optim.Adam(params, lr=rate, fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=128)
    luma=torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    tick=time.time()
    for step in range(1,steps+1):
        decay=.12+.88*(1+np.cos(np.pi*(step-1)/steps))/2
        optim.param_groups[0]['lr']=rate*decay*min(1.,.25+step/40)
        indices=[] if scene_errors is not None else None
        x,y=draw(bank,rng,batch,size,clean,indices)
        with torch.autocast('cuda',dtype=torch.float16):
            anchor=teacher(x[:clean]).float()
        with torch.enable_grad():
            with torch.autocast('cuda',dtype=torch.float16):
                pred=net(x)
            pred=pred.float()
            err=(pred-y)[:,:,12:-12,12:-12]
            rgb=err.abs().mean((1,2,3))
            dy=(err*luma).sum(1)
            rms=(dy.square().mean((1,2))+1e-5).sqrt()
            mimic=(pred[:clean]-anchor)[:,:,12:-12,12:-12].abs().mean()
            loss=(.4*rgb+.6*rms).mean()+.18*mimic
            if scene_errors is not None:
                domain=(torch.arange(batch,device='cuda')>=clean).long()
                scale=scene_errors[indices,domain]
                relative_mse=dy.square().mean((1,2))/scale
                loss=(.30*rgb+.25*rms+.45*.025*relative_mse).mean()+.18*mimic
        optim.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scaler.scale(loss).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(params,.8)
        scaler.step(optim)
        scaler.update()
        if step%4==0:
            torch._foreach_lerp_(ema_params,params,max(.055,4/(step+4)))
        if step%200==0:
            print('step',step,'seconds',round(time.time()-tick),'loss',round(float(loss),5),flush=True)
        if step in (120,600,1200,steps) or step%1800==0:
            checkpoint(ema,step)
    return ema


def main(stage):
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    hrs=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()]
    net=R.load()
    teacher=R.load()
    val=[(h,degrade(h),R.bicubic(h)) for h in hrs[38:]]
    before=evaluate(teacher,val)
    targets=R.targets()
    print('original',before.mean(0),'target risk / rms / bias',real_checks(teacher,targets).mean(0),flush=True)
    path='submission/edited.pt'
    if stage>1:
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    best=float('-inf') if stage==1 else float((evaluate(net,val)-before).mean(0)[0])
    def checkpoint(ema,step):
        nonlocal best
        delta=evaluate(ema,val)-before
        src,bc=delta.mean(0)
        print('validation',step,'delta means',delta.mean(0).round(4),
              'per image',delta.round(3).tolist(),flush=True)
        if src>best and bc>-.68:
            R.save(ema,path)
            best=float(src)
            print('saved',step,'real risk / rms / bias',real_checks(ema,targets).mean(0),flush=True)
    steps,rate,clean,scales,seed=STAGES[stage-1]
    bank=make_bank(hrs[:38],scales)
    optimize(net,teacher,bank,steps,rate,clean,seed,checkpoint,size=48 if stage==1 else 56)


def whole_images(net, val):
    out=[]
    for h,s,b in val:
        ref=R.to_t(h)
        scores=[]
        for im in (s,b):
            x=R.to_t(im)
            # Use a halo so interior tiles have surrounding context.
            hh,ww=x.shape[-2:]
            image=torch.empty_like(ref)
            for i in range(0,hh,192):
                for j in range(0,ww,192):
                    i0,j0=max(0,i-28),max(0,j-28)
                    i1,j1=min(hh,i+192),min(ww,j+192)
                    tile=x[:,i0:min(hh,i1+28),j0:min(ww,j1+28)]
                    pred=net(tile[None])[0]
                    image[:,4*i:4*i1,4*j:4*j1]=pred[:,4*(i-i0):4*(i1-i0),4*(j-j0):4*(j1-j0)]
            scores.append(R.psnr_y(image,ref))
        out.append(scores)
    return np.array(out)


def robustness(original, edited, hrs):
    from degrade import _sample
    for sigma in (1.4,2.2):
        val=[(h,_sample(h,sigma),R.bicubic(h)) for h in hrs]
        delta=(evaluate(edited,val)-evaluate(original,val)).mean(0)
        print('width sensitivity',sigma,'crop PSNR change',delta,flush=True)


def verify():
    hrs=[np.ascontiguousarray(x[:x.shape[0]//8*8,:x.shape[1]//8*8]) for x in R.fit_hr()[38:]]
    val=[(h,degrade(h),R.bicubic(h)) for h in hrs]
    original,edited=R.load(),R.load()
    state=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    print('state check',edited.load_state_dict(state,strict=True),flush=True)
    a,b=whole_images(original,val),whole_images(edited,val)
    print('whole original / edited',a.mean(0),b.mean(0),'delta',(b-a).round(3).tolist(),flush=True)
    print('whole mean gain',(b-a).mean(0),flush=True)
    print('crop mean gain',(evaluate(edited,val)-evaluate(original,val)).mean(0),flush=True)
    t=R.targets()
    for name,subset in [('all',t),('held out of target training',t[::3])]:
        ra,rb=real_checks(original,subset),real_checks(edited,subset)
        print('real',name,'risk/rms/bias',ra.mean(0),rb.mean(0),
              'risk improved',int((rb[:,0]<ra[:,0]).sum()),'of',len(subset),flush=True)
    robustness(original,edited,hrs)
    R.compare(degrade,32)


def scene_mse(net, bank, size=56):
    # Estimate a whole-scene MSE from stratified crops, separately for each domain.
    scales=[]
    w=torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    generator=torch.Generator(device='cuda').manual_seed(642)
    for hr,source,ordinary in bank:
        estimates=[]
        h,k=ordinary.shape[-2:]
        positions=[(int((h-size)*i),int((k-size)*j))
                   for i in (.08,.36,.64,.92) for j in (.08,.36,.64,.92)]
        ref=torch.stack([hr[:,4*i:4*(i+size),4*j:4*(j+size)] for i,j in positions]).float()/255
        for is_source,im in ((False,ordinary),(True,source)):
            x=torch.stack([im[:,i:i+size,j:j+size] for i,j in positions]).float()
            if is_source:
                noise=torch.randn(x.shape,device=x.device,generator=generator)
                x.add_(noise,alpha=7).round_().clamp_(0,255)
            with torch.autocast('cuda',dtype=torch.float16):
                pred=net((x/255).contiguous(memory_format=torch.channels_last)).float()
            dy=((pred-ref)*w).sum(1)[:,12:-12,12:-12]
            estimates.append(dy.square().mean().clamp_min((3/255)**2))
        scales.append(torch.stack(estimates))
    return torch.stack(scales)

def psnr_stage():
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    hrs=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()]
    val=[(h,degrade(h),R.bicubic(h)) for h in hrs[38:]]
    targets=R.targets()
    path='submission/edited.pt'
    net,teacher=R.load(),R.load()
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    original=whole_images(teacher,val).mean(0)
    start=whole_images(net,val).mean(0)
    starting_risk=real_checks(net,targets[::3])[:,0].mean()
    best=start[0]
    print('starting full PSNR',start,'risk',starting_risk,flush=True)
    bank=make_bank(hrs[:38],(1.,.82))
    scene_errors=scene_mse(net,bank)
    def checkpoint(ema,step):
        nonlocal best
        if step not in (1200,2000):
            return
        score=whole_images(ema,val).mean(0)
        risk=real_checks(ema,targets[::3])[:,0].mean()
        print('scene-weighted',step,'full gain',score-original,'increment',score-start,
              'unused-target risk',risk,flush=True)
        if score[0]>best and score[1]>original[1]-.65 and risk<=starting_risk+.15:
            R.save(ema,path)
            best=score[0]
            print('saved scene-weighted update',step,flush=True)
    optimize(net,teacher,bank,2000,0.000035,3,7324,checkpoint,size=56,scene_errors=scene_errors)


if __name__ == '__main__':
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',type=int,choices=range(1,len(STAGES)+2))
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    marker=Path('work/adapt_completed_stage.txt')
    completed=int(marker.read_text()) if marker.exists() else 0
    stage=args.stage if args.stage else completed+1
    if args.verify or stage>len(STAGES)+1:
        verify()
    else:
        import shutil
        output=Path('submission/edited.pt')
        backup=Path(f'work/adapt_stage_{stage}_input.pt')
        if stage>1:
            if backup.exists():
                shutil.copyfile(backup,output)
            else:
                temporary=backup.with_suffix('.tmp')
                shutil.copyfile(output,temporary)
                temporary.replace(backup)
        if stage==len(STAGES)+1:
            psnr_stage()
        else:
            main(stage)
        pending=marker.with_suffix('.tmp')
        pending.write_text(str(stage))
        pending.replace(marker)
        if backup.exists():
            backup.unlink()
        if stage==len(STAGES)+1:
            verify()

