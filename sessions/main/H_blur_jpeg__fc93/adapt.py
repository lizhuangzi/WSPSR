import os
import sys
import time
import math
import numpy as np
import torch
import resolve as R
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from degrade import degrade

DEVICE = "cuda"
PATCH = 40
BATCH = 12
TRAIN_COUNT = 40

def uint(img):
    return torch.from_numpy(np.ascontiguousarray(img)).to(DEVICE).permute(2,0,1).contiguous()

def infer(net, x):
    # Retain neighbouring context when reconstructing large images.
    _,h,w = x.shape
    out = torch.empty((3,4*h,4*w),device=DEVICE,dtype=torch.uint8)
    for y in range(0,h,128):
        for a in range(0,w,128):
            top,left = max(0,y-16),max(0,a-16)
            bottom,right = min(h,y+128),min(w,a+128)
            tile = x[:,top:bottom+16,left:right+16][None].float().div_(255)
            with torch.autocast(device_type=DEVICE, dtype=torch.float16):
                pred = net(tile.contiguous(memory_format=torch.channels_last))[0].float()
            pred = pred[:,4*(y-top):4*(bottom-top),4*(a-left):4*(right-left)]
            out[:,4*y:4*bottom,4*a:4*right] = pred.clamp(0,1).mul(255).round().byte()
    return out

def validation(net, val):
    scores = []
    for hr,source,bc in val:
        scores.append([R.psnr_y(infer(net,x).float()/255, hr.float()/255) for x in (source,bc)])
    return np.asarray(scores)

def data(net):
    train,val=[],[]
    for i,h in enumerate(R.fit_hr()):
        h = np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        hr,bc,src = uint(h),uint(R.bicubic(h)),uint(degrade(h))
        if i < TRAIN_COUNT:
            train.append((hr,src,bc,infer(net,bc)))
        else:
            val.append((hr,src,bc))
    return train,val

def draw(train,rng,clean_fraction,augmented):
    inputs,targets,refs,origins=[],[],[],[]
    clean = round(BATCH*clean_fraction)
    for j in range(BATCH):
        hr,src,bc,teacher = train[rng.randint(len(train))]
        if j >= clean and augmented and rng.rand()<.7:
            hr,src=augmented[rng.randint(len(augmented))]
        x = bc if j < clean else src
        y,a = rng.randint(x.shape[1]-PATCH+1),rng.randint(x.shape[2]-PATCH+1)
        p = x[:,y:y+PATCH,a:a+PATCH]
        q = hr[:,4*y:4*(y+PATCH),4*a:4*(a+PATCH)]
        t = teacher[:,4*y:4*(y+PATCH),4*a:4*(a+PATCH)] if j < clean else None
        axes = tuple(i for i in (1,2) if rng.randint(2))
        rotate = rng.randint(2)
        if j >= clean:
            origin_y, origin_x = -y % 8, -a % 8
            if 1 in axes: origin_y = (PATCH-origin_y) % 8
            if 2 in axes: origin_x = (PATCH-origin_x) % 8
            origins.append((origin_x,origin_y) if rotate else (origin_y,origin_x))
        def aug(z):
            if axes: z=z.flip(axes)
            return z.transpose(1,2) if rotate else z
        inputs.append(aug(p))
        targets.append(aug(q))
        if t is not None: refs.append(aug(t))
    def pack(z):
        return torch.stack(z).contiguous(memory_format=torch.channels_last).float().div_(255)
    return pack(inputs),pack(targets),pack(refs),origins



def augmented_source_tiles(seed, n_per_scene=64):
    import cv2
    rng=np.random.RandomState(seed)
    tiles=[]
    # Random HR crops change the subpixel sampling phase and JPEG block origin.
    # Resize part of the crops to increase the range of edge widths.
    n=80*4
    for h in R.fit_hr(TRAIN_COUNT):
        for j in range(n_per_scene):
            side=n if j%2==0 else rng.randint(n,481)
            y=rng.randint(h.shape[0]-side+1)
            a=rng.randint(h.shape[1]-side+1)
            tile=h[y:y+side,a:a+side]
            if side!=n:
                tile=cv2.resize(tile,(n,n),interpolation=cv2.INTER_AREA)
            if j%3!=0:
                gamma=rng.uniform(.82,1.18)
                gain=rng.uniform(.94,1.06)*rng.uniform(.97,1.03,(1,3))
                offset=rng.uniform(-4,4)
                table=np.clip(np.rint((np.arange(256)[:,None]/255.)**gamma*255*gain+offset),0,255).astype(np.uint8)
                tile=table[tile,np.arange(3)]
            tiles.append((uint(tile),uint(degrade(tile))))
    return tiles


JPEG_LUMA_TABLE = [
    [16,11,10,16,24,40,51,61], [12,12,14,19,26,58,60,55],
    [14,13,16,24,40,57,69,56], [14,17,22,29,51,87,80,62],
    [18,22,37,56,68,109,103,77], [24,35,55,64,81,104,113,92],
    [49,64,78,87,103,121,120,101], [72,92,95,98,112,100,103,99],
]


def dct_basis():
    grid = torch.arange(8, device=DEVICE)
    basis = .5*torch.cos(math.pi/16*grid[:,None]*(2*grid[None,:]+1))
    basis[0] *= 2**-.5
    return basis

def check_pipeline():
    """Identify the final quantizer and compare the model against real LR statistics."""
    import cv2
    targets = R.targets()
    dct = dct_basis()
    base = torch.tensor(JPEG_LUMA_TABLE, device=DEVICE).flatten()[:32]
    qualities = list(range(15,99))
    chosen = []
    for image in targets:
        rgb = R.to_t(image)*255
        lum = (rgb*rgb.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
        blocks = lum.unfold(0,8,8).unfold(1,8,8).reshape(-1,8,8)
        coeff = (dct @ (blocks-128) @ dct.T).flatten(1)[:,:32]
        errors = []
        for q in qualities:
            scale = 5000//q if q<50 else 200-2*q
            step = ((base*scale+50)//100).clamp(1,255)
            valid = (coeff.abs()>.6*step) & (step>2)
            count = valid.sum(0)
            relative = coeff/step
            residual = (relative-relative.round()).abs()
            good = count>20
            errors.append(float(((residual*valid).sum(0)/count.clamp_min(1))[good].mean())
                          if good.any() else 1.)
        chosen.append(qualities[int(np.argmin(errors))])
    print('selected JPEG qualities by target image',chosen,flush=True)
    R.compare(degrade,n=36)
    # Compare the portable separable resize plus codec with the supplied reference resize.
    for h in R.fit_hr(2):
        h = h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        bc = R.bicubic(h)
        encoded = cv2.imencode('.jpg',bc[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,41])[1]
        equivalent = cv2.imdecode(encoded,cv2.IMREAD_COLOR)[:,:,::-1]
        print('reference resize and encode, RGB code MAE',
              float(np.abs(equivalent.astype(np.int16)-degrade(h)).mean()),flush=True)


class JPEGCellLoss:
    """Penalise clean-luma predictions outside an observed JPEG quantisation bin."""
    def __init__(self):
        x = torch.arange(16, device=DEVICE).float().sub(7.5).abs().div(4)
        k = torch.where(x <= 1, 1.5*x**3 - 2.5*x**2 + 1,
                        -.5*x**3 + 2.5*x**2 - 4*x + 2)
        k = k / k.sum()
        self.kernel = (k[:, None] * k[None, :])[None, None]
        self.dct = dct_basis()
        table = torch.tensor(JPEG_LUMA_TABLE, device=DEVICE)
        self.spacing = ((table * (5000//41) + 50)//100).float()
        self.luma = self.kernel.new_tensor([.299, .587, .114]).view(1, 3, 1, 1)

    def __call__(self, sr, observed, origins):
        import torch.nn.functional as F
        width = observed.shape[-1] - 24
        def blocks(z):
            # Origins name the first complete compression block after augmentation.
            crops = [t[0, y+8:y+8+width, x+8:x+8+width] for t,(y,x) in zip(z,origins)]
            return torch.stack(crops).unfold(1,8,8).unfold(2,8,8)
        clean_y = (sr.float().clamp(0,1)*self.luma).sum(1,keepdim=True)
        low_y = F.conv2d(clean_y, self.kernel, stride=4, padding=6)
        pred = self.dct @ (255*blocks(low_y)-128) @ self.dct.T
        observed_y = (observed*self.luma).sum(1,keepdim=True)
        coef = self.dct @ (255*blocks(observed_y)-128) @ self.dct.T
        center = (coef/self.spacing).round()*self.spacing
        # Saturation can move the decoded RGB out of the encoder's luma bin.
        interior = ((observed > 1/255) & (observed < 254/255)).all(1,keepdim=True)
        valid = blocks(interior).all(-1,keepdim=True).all(-2,keepdim=True)
        valid = valid & ((coef-center).abs() < 2)
        overflow = ((pred-center).abs() - (.5*self.spacing+1)).clamp_min(0)
        mse = (overflow.square()*valid).sum()/valid.sum().clamp_min(1)
        return (mse+.01).sqrt()/255


def objective(pred,truth,teacher,focus_luma):
    region = (slice(None),slice(None),slice(12,-12),slice(12,-12))
    pred,truth,teacher = pred[region].float(),truth[region],teacher[region]
    n = len(teacher)
    err = pred-truth
    weights = err.new_tensor([.299,.587,.114]).view(1,3,1,1)
    err_y=(err*weights).sum(dim=1)
    loss = .60*err.abs().mean((1,2,3))+.40*(err_y.square().mean((1,2))+.000004).sqrt()
    if focus_luma:
        rmse=(err_y[n:].square().mean((1,2))+.000004).sqrt()
        importance=(.04/(rmse.detach()+.014)).pow(.4).clamp(.65,1.65)
        source=(importance*(.22*err[n:].abs().mean((1,2,3))+.78*rmse)).mean()
        return source+.36*(.40*loss[:n].mean()+.60*(pred[:n]-teacher).abs().mean())
    return loss[n:].mean()+.7*(.40*loss[:n].mean()+.60*(pred[:n]-teacher).abs().mean())

def learn(net,ema,train,val,baseline,steps,lr,clean_fraction,seed,on_check,interval,augmented,focus_luma,use_cells):
    scaler=torch.amp.GradScaler("cuda",init_scale=128.)
    rng=np.random.RandomState(seed)
    params=list(net.parameters())
    for p in params: p.requires_grad_(True)
    ema_params=list(ema.parameters())
    opt=torch.optim.Adam(params,lr=lr,fused=True)
    cell_loss=JPEGCellLoss() if use_cells else None
    t0=time.monotonic()
    stat=[]
    for i in range(1,steps+1):
        opt.param_groups[0]["lr"] = lr*(.15+.85*(1+math.cos(math.pi*(i-1)/steps))/2)
        x,hr,bc_ref,origins=draw(train,rng,clean_fraction,augmented)
        with torch.enable_grad():
            with torch.autocast(device_type=DEVICE,dtype=torch.float16):
                pred=net(x)
            loss=objective(pred,hr,bc_ref,focus_luma)
            if cell_loss is not None:
                clean=len(bc_ref)
                loss=loss+.30*cell_loss(pred[clean:],x[clean:],origins)
            scaled_loss=scaler.scale(loss)
        opt.zero_grad(set_to_none=True)
        scaled_loss.backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params,1.)
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            torch._foreach_lerp_(ema_params,params, max(.012,1/(1+i)))
        stat.append(loss.detach())
        if i%100==0:
            print('iteration',i,'objective',round(float(torch.stack(stat).mean()),6),'seconds', round(time.monotonic()-t0),flush=True)
            stat.clear()
        if i%interval==0 or i==steps:
            scores=validation(ema,val)
            delta=scores-baseline
            print('validation',i,'mean',scores.mean(0).round(3),'delta',delta.mean(0).round(3),'per-image delta',delta.round(2).tolist(),flush=True)
            on_check(ema,i,scores)



# Steps, initial learning rate, share of clean examples, evaluation interval.
SCHEDULE = [
    (1800, 1.2e-4, 1/3, 450),
    (3600, 7.0e-5, 1/3, 900),
    (5000, 9.0e-5, 1/4, 1000),
    (4200, 6.0e-5, 1/4, 1050),
]

def target_checks(models):
    def measures(im,pred):
        clean=R.bicubic(pred)
        back=degrade(pred)
        def y(z):
            return (R.to_t(z)*zweights).sum(0)*255
        observed,est,roundtrip = y(im),y(clean),y(back)
        def block(z):
            ds=[]
            for a in (z,z.T):
                d=a.diff(dim=1).abs()
                p=torch.stack([d[:,j::8].mean() for j in range(8)])
                ds.append(p[7]/p[:7].mean())
            return torch.stack(ds).mean()
        keep=(slice(4,-4),slice(4,-4))
        return [float(block(observed)),float(block(est)),float((roundtrip-observed)[keep].abs().mean()),float((est-observed)[keep].mean())]
    zweights=torch.tensor([.299,.587,.114],device=DEVICE)[:,None,None]
    for name,m in models:
        rows=[]
        for im in R.targets():
            pred=infer(m,uint(im)).permute(1,2,0).contiguous().cpu().numpy()
            rows.append(measures(im,pred))
        print('target checks',name,'input and estimated clean block ratios, roundtrip Y MAE, mean Y offset',np.mean(rows,0).round(3).tolist(),flush=True)

def transfer_check(net,teacher):
    import cv2
    stats=[]
    zs=[]
    for h in R.fit_hr()[TRAIN_COUNT:]:
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        box=cv2.resize(h,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
        packed=cv2.imencode('.jpg',box[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,41])[1]
        lr=uint(cv2.imdecode(packed,cv2.IMREAD_COLOR)[:,:,::-1])
        gt=uint(h).float()/255
        stats.append([R.psnr_y(infer(m,lr).float()/255,gt) for m in (teacher,net)])
        # A second ordinary-input check uses float32 and a single untiled crop.
        b=uint(R.bicubic(h))
        y,a=(b.shape[1]-128)//2,(b.shape[2]-128)//2
        p=b[:,y:y+128,a:a+128][None].float()/255
        g=gt[:,4*y:4*(y+128),4*a:4*(a+128)]
        zs.append([R.psnr_y(m(p)[0],g,border=32) for m in (teacher,net)])
    for tag,raw in [('area plus JPEG',stats),('float32 bicubic crops',zs)]:
        raw=np.asarray(raw)
        print('transfer',tag,'means',raw.mean(0).round(3).tolist(),'per-image delta',(raw[:,1]-raw[:,0]).round(3).tolist(),flush=True)


def full_precision_check(net, teacher, val):
    # One unpadded forward pass at the original image dimensions.
    scores=[]
    for hr,source,clean in val:
        truth=hr.float()/255
        row=[]
        for image in (source,clean):
            image=image[None].float()/255
            row.extend(R.psnr_y(model(image)[0],truth) for model in (teacher,net))
        scores.append(row)
    scores=np.asarray(scores)
    print('full-frame float32, original/edited source then original/edited clean',
          scores.round(4).tolist(),'means',scores.mean(0).round(4).tolist(),flush=True)

def calibrate_readout(net, train, val, baseline, best):
    """Ridge-fit a common RGB output correction against scene-weighted Y errors."""
    import json
    layer=net.model[10]
    for p in net.parameters():
        p.requires_grad_(False)
    rng=np.random.RandomState(1409)
    torch.manual_seed(1409)
    groups=[R._new(layer.in_channels,1) for _ in range(2)]
    totals=[0.,0.]
    tap=[]
    hook=layer.register_forward_pre_hook(lambda module,inputs: tap.append(inputs[0]))
    luma=torch.tensor([.299,.587,.114],device=DEVICE).view(1,3,1,1)
    try:
        for hr,source,clean,teacher in train:
            for domain,img in enumerate((source,clean)):
                gram,rhs=R._new(layer.in_channels,1)
                mse_sum=0.
                count=0
                for _ in range(4):
                    xs,ys,ts=[],[],[]
                    for _ in range(4):
                        row=rng.randint(img.shape[1]-64+1)
                        col=rng.randint(img.shape[2]-64+1)
                        xs.append(img[:,row:row+64,col:col+64])
                        ys.append(hr[:,4*row:4*(row+64),4*col:4*(col+64)])
                        if domain: ts.append(teacher[:,4*row:4*(row+64),4*col:4*(col+64)])
                    x=torch.stack(xs).float()/255
                    truth=torch.stack(ys).float()/255
                    pred=net(x.contiguous(memory_format=torch.channels_last))
                    z=tap.pop()
                    error=((truth-pred.clamp(0,1))*luma).sum(1)
                    if domain:
                        teacher_error=((torch.stack(ts).float()/255-pred.clamp(0,1))*luma).sum(1)
                        desired=.5*teacher_error+.5*error
                    else:
                        desired=error
                    # 3072 sampled responses per patch, omitting its padded border.
                    iy=torch.randint(16,240,(4,3072),device=DEVICE)
                    ix=torch.randint(16,240,(4,3072),device=DEVICE)
                    ib=torch.arange(4,device=DEVICE)[:,None]
                    views=z.unfold(2,3,1).unfold(3,3,1).permute(0,2,3,1,4,5)
                    design=views[ib,iy-1,ix-1].reshape(iy.numel(),-1)
                    design=torch.cat((design,torch.ones_like(design[:,:1])),1)
                    derivative=(((pred>0)&(pred<1))*luma).sum(1)
                    design*=derivative[ib,iy,ix].reshape(-1,1)
                    residual=desired[ib,iy,ix].reshape(-1,1)
                    gram+=(design.T@design).double()
                    rhs+=(design.T@residual).double()
                    mse_sum+=float(error[ib,iy,ix].square().sum())
                    count+=iy.numel()
                weight=1/max(mse_sum/count,.0001)
                groups[domain][0].add_(gram,alpha=weight)
                groups[domain][1].add_(rhs,alpha=weight)
                totals[domain]+=weight*count
    finally:
        hook.remove()
    gram=.75*groups[0][0]/totals[0]+.25*groups[1][0]/totals[1]
    rhs=.75*groups[0][1]/totals[0]+.25*groups[1][1]/totals[1]
    solution=R._solve(gram,rhs,1e-4).float().flatten()
    old_w,old_b=layer.weight.clone(),layer.bias.clone()
    for fraction in (.5,1.):
        layer.weight.copy_(old_w+fraction*solution[:-1].reshape(1,layer.in_channels,3,3))
        layer.bias.copy_(old_b+fraction*solution[-1])
        scores=validation(net,val)
        drop=baseline[:,1]-scores[:,1]
        metric=scores[:,0].mean()-.12*max(0,drop.mean())
        print('readout gain',fraction,'mean PSNR',scores.mean(0).round(4).tolist(),
              'delta',(scores-baseline).round(3).tolist(),flush=True)
        if drop.mean()<.72 and np.quantile(drop,.8)<1.05 and metric>best['metric']:
            best.update(metric=float(metric),stage='readout',gain=fraction)
            R.save(net,'submission/edited.pt')
            with open('work/training_selection.json','w') as f: json.dump(best,f)
    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True),strict=True)


def run():
    global PATCH
    import copy
    import json
    torch.manual_seed(731)
    torch.backends.cudnn.allow_tf32=True
    os.makedirs('submission',exist_ok=True)
    net=R.load().to(memory_format=torch.channels_last)
    path='submission/edited.pt'
    meta='work/training_selection.json'
    # Each invocation fits within the remote service's 1500-second job limit.
    progress='work/adapt_next_stage.txt'
    if os.path.isfile(progress):
        with open(progress) as f:
            next_stage=int(f.read())
    else:
        next_stage=0
    resume=int(os.environ.get('START_STAGE',next_stage))
    if resume > len(SCHEDULE):
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        print('All stages complete. Verified',path,flush=True)
        return
    stop=int(os.environ.get('END_STAGE',2 if resume==0 else min(len(SCHEDULE),resume+1)))
    if resume in (0,3):
        check_pipeline()
    print('building paired examples',flush=True)
    if not resume:
        R.save(net,path)
    train,val=data(net)
    print('measuring baseline',flush=True)
    baseline=validation(net,val)
    print('original scores',baseline.round(3).tolist(),'mean',baseline.mean(0).round(3).tolist(),flush=True)
    if resume:
        with open(meta) as f: best=json.load(f)
    else:
        best={'metric':float(baseline.mean(0)[0]), 'stage':-1,'step':0}
    def checkpoint(m,i,scores):
        source,clean=scores.mean(0)
        loss=(baseline[:,1]-scores[:,1])
        # Include a small preference for ordinary-input quality among close candidates.
        metric=source-.12*max(0,loss.mean())
        if loss.mean()<.72 and np.quantile(loss,.8)<1.05 and metric>best['metric']:
            best.update(metric=float(metric),stage=stage,step=i)
            R.save(m,path)
            with open(meta,'w') as f: json.dump(best,f)
            print('saved',best,flush=True)
    for stage in range(resume,stop):
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        ema=copy.deepcopy(net)
        for p in ema.parameters():p.requires_grad_(False)
        PATCH=(40,40,48,56)[stage]
        steps,lr,clean_fraction,interval=SCHEDULE[stage]
        augmented=augmented_source_tiles(731+stage) if stage else []
        learn(net,ema,train,val,baseline,steps,lr,clean_fraction,731+stage,checkpoint,interval,augmented,stage>=2,stage==3)
        del augmented
        del ema
        with open(progress,'w') as f: f.write(str(stage+1))
    test=R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    if stop==len(SCHEDULE):
        calibrate_readout(net,train,val,baseline,best)
    print('final choice',best,flush=True)
    if os.environ.get('CHECK_REAL','1')=='1':
        target_checks([('original',test),('edited',net)])
        transfer_check(net,test)
        if stop==len(SCHEDULE):
            full_precision_check(net,test,val)
    if stop==len(SCHEDULE):
        with open(progress,'w') as f: f.write(str(len(SCHEDULE)+1))

if __name__=='__main__':
    run()









