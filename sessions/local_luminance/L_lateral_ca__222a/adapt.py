"""One call trains one stage. Repeat the same call to run the remaining stages."""
import copy
import functools
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

PATH = 'submission/edited.pt'
NEXT = Path('work/adaptation-stage.txt')
LAYOUT = torch.channels_last
SCALES = (1/1.0115, 1., 1/.9885)
# Updates, initial Adam rate, LR patch size, clean pairs, modeled pairs.
STAGES = [(2600, 1.35e-4, 40, 3, 9),
          (3000, 8.0e-5, 48, 3, 9),
          (3700, 6.0e-5, 56, 3, 9)]


def byte_tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a)).cuda().permute(2,0,1)


def prewarp(x):
    """Differentiable HR prefilter and area sampling from degrade.py, NCHW."""
    radius = 6
    pos = torch.arange(-radius,radius+1,device=x.device)
    g = torch.exp(-.5*(pos/1.8).square())
    taps = F.conv1d((g/g.sum())[None,None],x.new_full((1,1,4),.25),padding=3)
    filt = taps.reshape(1,1,1,-1).expand(3,1,1,-1).contiguous()
    for _ in range(2):
        x = F.pad(x,(radius,radius,0,0),mode='reflect')
        x = F.conv2d(x,filt,stride=(1,4),groups=3).transpose(-1,-2)
    return x


def grid_at(y,x,h,w,size,margin=0):
    axis = torch.arange(size,device='cuda',dtype=torch.float32)
    v,u = torch.meshgrid(axis,axis,indexing='ij')
    displacement = axis.new_tensor(SCALES)[:,None,None]-1
    xx = u+margin+displacement*(u+x-(w-1)/2)
    yy = v+margin+displacement*(v+y-(h-1)/2)
    return torch.stack((2*xx/(size+2*margin-1)-1,2*yy/(size+2*margin-1)-1),-1)


@functools.lru_cache(None)
def warp_basis(n,scale):
    # Matrix for one axis of the measured bilinear warp, including reflection.
    i = torch.arange(n,device='cuda')
    p = (n-1)*.5+(i-(n-1)*.5)*scale
    p = torch.minimum(p.abs(),2*(n-1)-p)
    lo = p.floor().long()
    f = p-lo
    A = torch.zeros(n,n,device='cuda')
    A[i,lo] = 1-f
    A.index_put_((i,(lo+1).clamp_max(n-1)),f,accumulate=True)
    e,v = torch.linalg.eigh(A.T@A)
    return A,e.clamp_min(0),v


def aligned_observation(x):
    """Estimate the pre-warp LR on real images. Used only for supervision."""
    _,h,w = x.shape
    yy,xx = torch.meshgrid(torch.linspace(-1,1,h,device='cuda'),
                           torch.linspace(-1,1,w,device='cuda'),indexing='ij')
    grid = torch.stack((xx,yy),-1)
    green = x[1]
    def local_mean(a):
        return F.avg_pool2d(F.pad(a[None,None],(3,)*4,mode='reflect'),7,1)[0,0]
    mg = local_mean(green)
    var = (local_mean(green.square())-mg.square()).clamp_min(0)
    result = x.clone()
    for c in (0,2):
        scale = SCALES[c]
        rough = F.grid_sample(x[None,c:c+1],(grid/scale)[None],mode='bicubic',
                              padding_mode='reflection',align_corners=True)[0,0]
        mr = local_mean(rough)
        slope = ((local_mean(rough*green)-mr*mg)/(var+.00006)).clamp(-1.5,2.5)
        prior = local_mean(slope)*green+local_mean(mr-slope*mg)
        ay,ey,vy = warp_basis(h,scale)
        ax,ex,vx = warp_basis(w,scale)
        resid = x[c]-ay@prior@ax.T
        rhs = (ay@vy).T@resid@(ax@vx)
        result[c] = (prior+vy@(rhs/(ey[:,None]*ex+.055**2))@vx.T).clamp(0,1)
    return result


def make_pair(a):
    hr = byte_tensor(a)
    registered = prewarp(hr[None].float())[0].half()
    return hr,byte_tensor(R.bicubic(a)),byte_tensor(degrade(a)),registered


def datasets(stage):
    train,valid = [],[]
    for i,a in enumerate(R.fit_hr()):
        h,w = a.shape[:2]
        a = np.ascontiguousarray(a[:h//8*8,:w//8*8])
        item = make_pair(a)
        (train if i<38 else valid).append(item)
    if stage>=2:
        scaled = []
        for hr,_,_,_ in train:
            h,w = hr.shape[-2:]
            size = (int(.75*h)//8*8,int(.75*w)//8*8)
            resized = F.interpolate(hr[None].float()/255,size=size,mode='bicubic',
                                    antialias=True,align_corners=False)
            scaled.append(make_pair(R.to_img(resized[0])))
        train.extend(scaled)
    real = []
    for a in R.targets()[:15]:
        raw = byte_tensor(a)
        real.append((raw,aligned_observation(raw.float()/255).half()))
    return train,valid,real


def crop(t,y,x,n,factor=1):
    return t[:,factor*y:factor*(y+n),factor*x:factor*(x+n)]


def orient(x,code):
    if code&1:x=x.flip([-1])
    if code&2:x=x.flip([-2])
    if code&4:x=x.transpose(-2,-1)
    return x


def desaturate(x,s):
    x = x.float()
    return s*x+(1-s)*(.299*x[0]+.587*x[1]+.114*x[2])[None]


def minibatch(data,real,rng,nclean,nsrc,size,stage):
    inputs,labels,grids,aligned_labels,scene_ids = [],[],[],[],[]
    for j in range(nclean+nsrc):
        index = rng.randint(38)
        if stage>=2 and rng.rand()<.16:
            index += 38
        hr,bc,src,aligned = data[index]
        if j>=nclean:
            scene_ids.append(index)
        h,w = bc.shape[-2:]
        move = j>=nclean and rng.rand()<.75
        m = 5 if move else 0
        y,x = rng.randint(m,h-size-m+1),rng.randint(m,w-size-m+1)
        label = crop(hr,y,x,size,4)
        if move:
            # Render the same content at a randomly selected field position.
            vy,vx = rng.randint(h-size+1),rng.randint(w-size+1)
            grid = grid_at(vy,vx,h,w,size,m)
            region = crop(aligned,y-m,x-m,size+2*m).float()
            if stage and rng.rand()<.25:
                s = rng.uniform(.05,1)
                region,label = desaturate(region,s),desaturate(label,s)
            lr = F.grid_sample(region[:,None],grid,align_corners=True)[:,0].round().byte()
        else:
            lr = crop(bc if j<nclean else src,y,x,size)
        code = rng.randint(8)
        inputs.append(orient(lr,code))
        labels.append(orient(label,code))
    for _ in range(2):
        raw,aligned = real[rng.randint(len(real))]
        h,w = raw.shape[-2:]
        y,x = rng.randint(h-size+1),rng.randint(w-size+1)
        inputs.append(crop(raw,y,x,size))
        aligned_labels.append(crop(aligned,y,x,size))
        grids.append(grid_at(y,x,h,w,size))
    convert = lambda items:torch.stack(items).float().contiguous(memory_format=LAYOUT)/255
    return convert(inputs),convert(labels),torch.stack(grids),torch.stack(aligned_labels).float(),scene_ids


def error_loss(d,weight_y,floor,l1):
    y = .299*d[:,0]+.587*d[:,1]+.114*d[:,2]
    power = weight_y*y.square().mean((1,2))+(1-weight_y)*d.square().mean((1,2,3))
    return (power+floor).sqrt().mean()+l1*d.abs().mean()


def paired_loss(p,t,weight_y=.65):
    return error_loss((p-t)[:,:,16:-16,16:-16],weight_y,.00006,.2)


def real_loss(pred,raw,grid,reference):
    low = prewarp(pred.clamp(0,1))
    n,c,h,w = low.shape
    reproj = F.grid_sample(low.reshape(n*c,1,h,w),grid.flatten(0,1),
                           align_corners=True,padding_mode='reflection').reshape(n,c,h,w)
    valid = (slice(None),slice(None),slice(7,-7),slice(7,-7))
    obs = error_loss((reproj-raw)[valid],.35,.000012,.55)
    reg = error_loss((low-reference)[valid],.60,.000025,.3)
    return .40*obs+.28*reg


def validation(net,data):
    results = []
    size = 80
    for hr,bc,src,_ in data:
        h,w = bc.shape[-2:]
        pos = [(int(y*(h-size)),int(x*(w-size))) for y,x in
               [(.04,.06),(.09,.92),(.51,.48),(.83,.13),(.90,.89)]]
        truth = [crop(hr,y,x,size,4).float()/255 for y,x in pos]
        row = []
        for lr in (bc,src):
            x = torch.stack([crop(lr,y,v,size) for y,v in pos]).float()/255
            with torch.autocast('cuda',dtype=torch.float16):
                pred = net(x.contiguous(memory_format=LAYOUT)).float()
            d = np.asarray([R.psnr_y(a,b,border=16) for a,b in zip(pred,truth)])
            row.append(-10*np.log10(np.mean(10**(-d/10))))
        results.append(row)
    return np.asarray(results)


def alternate_validation_data(data):
    # Another factorization consistent with the sensor measurements. Used only
    # to stress-test validation, never to replace the paired training camera.
    result = []
    v = torch.arange(-2,3,device='cuda')
    g = (-.5*(v/.525).square()).exp()
    g = g/g.sum()
    for hr,bc,_,aligned in data:
        lr = F.interpolate(hr[None].float(),scale_factor=.25,mode='bicubic',
                           antialias=True,align_corners=False)[0]
        smooth = F.conv2d(F.pad(lr[:,None],(2,)*4,mode='reflect'),(g[:,None]*g[None,:])[None,None])
        h,w = lr.shape[-2:]
        yy,xx = torch.meshgrid(torch.linspace(-1,1,h,device='cuda'),
                               torch.linspace(-1,1,w,device='cuda'),indexing='ij')
        grid = torch.stack((xx,yy),-1)[None]*lr.new_tensor(SCALES)[:,None,None,None]
        src = F.grid_sample(smooth,grid,align_corners=True,padding_mode='reflection')
        result.append((hr,bc,src[:,0].round().clamp(0,255).byte(),aligned))
    return result


def select_final(net,averaged,start_file,valid,baseline):
    alternate = alternate_validation_data(valid)
    previous = torch.load(start_file,map_location='cuda',weights_only=True)
    final = averaged.state_dict()
    best_score = -np.inf
    best_fraction = None
    for fraction in (0.,.5,1.):
        for k,t in net.state_dict().items():
            t.copy_(torch.lerp(previous[k],final[k],fraction))
        clean,source = validation(net,valid).mean(0)
        stress = validation(net,alternate)[:,1].mean()
        delta = clean-baseline[:,0].mean()
        print('selection',fraction,'clean delta, nominal, alternate',np.round([delta,source,stress],3),flush=True)
        score = .75*source+.25*stress
        if delta>=-.65 and score>best_score:
            best_score,best_fraction = score,fraction
    if best_fraction is None:
        best_fraction = 0.
    for k,t in net.state_dict().items():
        t.copy_(torch.lerp(previous[k],final[k],best_fraction))
    R.save(net,PATH)
    print('saved final fraction',best_fraction,flush=True)


def train(stage,start_file=None):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    data,valid,real = datasets(stage)
    teacher = R.load().to(memory_format=LAYOUT)
    net = R.load().to(memory_format=LAYOUT)
    if start_file is not None:
        net.load_state_dict(torch.load(start_file,map_location='cpu',weights_only=True))
    baseline = validation(teacher,valid)
    if stage>=2:
        # Estimate scene difficulty before optimization so high-error pixels
        # contribute proportionally within a scene, as in image-level PSNR.
        training_db = validation(net,data)[:,1]
        scene_mse = torch.tensor((255/219)**2 * 10**(-training_db/10),device='cuda',dtype=torch.float32)
    net.requires_grad_(True)
    averaged = copy.deepcopy(net).requires_grad_(False)
    steps,lr,size,nclean,nsrc = STAGES[stage]
    opt = torch.optim.Adam(net.parameters(),lr=lr,fused=True)
    scaler = torch.amp.GradScaler('cuda',init_scale=256)
    rng = np.random.RandomState(9293+stage)
    start = time.monotonic()
    for step in range(1,steps+1):
        x,hr,grid,ref,scene_ids = minibatch(data,real,rng,nclean,nsrc,size,stage)
        opt.param_groups[0]['lr'] = lr*(.10+.90*(1+np.cos(np.pi*(step-1)/steps))*.5)
        with torch.autocast('cuda',dtype=torch.float16):
            target_clean = teacher(x[:nclean]).float()
        with torch.enable_grad():
            with torch.autocast('cuda',dtype=torch.float16):
                out = net(x).float()
            source = paired_loss(out[nclean:-2],hr[nclean:],.86 if stage else .76)
            if stage>=2:
                d = (out[nclean:-2]-hr[nclean:])[:,:,16:-16,16:-16]
                lum = .299*d[:,0]+.587*d[:,1]+.114*d[:,2]
                mse = .90*lum.square().mean((1,2))+.10*d.square().mean((1,2,3))
                scaled_mse = (.018*mse/(scene_mse[scene_ids]+.00020)).mean()
                source = .58*source+.42*scaled_mse
            clean = paired_loss(out[:nclean],hr[:nclean])
            preserve = paired_loss(out[:nclean],target_clean)
            loss = source+.2*clean+(.32 if stage else .50)*preserve
            loss = loss+real_loss(out[-2:],x[-2:],grid,ref)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        scaler.step(opt)
        scaler.update()
        if step%8==0:
            torch._foreach_lerp_(list(averaged.parameters()),list(net.parameters()),.065)
        if step%200==0 or step==steps:
            print('stage',stage,'step',step,'loss',round(loss.item(),5),
                  'seconds',round(time.monotonic()-start,1),flush=True)
        if (stage==0 and step==100) or step%600==0 or step==steps:
            R.save(averaged,PATH)
    scores = validation(averaged,valid)
    print('validation means',scores.mean(0).round(3),'base',baseline.mean(0).round(3),
          'deltas',(scores-baseline).round(3).tolist(),flush=True)
    if stage==2:
        select_final(net,averaged,start_file,valid,baseline)


def readout_refinement():
    """Calibrate the last 3x3 convolution with scene-weighted ridge regression."""
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    data,valid,_ = datasets(0)
    net = R.load().to(memory_format=LAYOUT)
    net.load_state_dict(torch.load(PATH,map_location='cpu',weights_only=True))
    teacher = R.load().to(memory_format=LAYOUT)
    clean_base = validation(teacher,valid)[:,0].mean()
    scales = (255/219)**2 * 10**(-validation(net,data)/10)
    rng = np.random.RandomState(32411)
    gram,rhs = R._new(64,3)
    captured = []
    def take_features(module,args):
        captured.append(args[0])
    last = net.model[10]
    hook = last.register_forward_pre_hook(take_features)
    size = 44
    for _ in range(180):
        xs,ys,weights = [],[],[]
        for j in range(12):
            index = rng.randint(len(data))
            hr,bc,source,_ = data[index]
            domain = int(j>=3)
            lr = source if domain else bc
            h,w = lr.shape[-2:]
            y,x = rng.randint(h-size+1),rng.randint(w-size+1)
            code = rng.randint(8)
            xs.append(orient(crop(lr,y,x,size),code))
            ys.append(orient(crop(hr,y,x,size,4),code))
            # Bound the weight of near-perfect scenes. The first three clean
            # crops together have comparable influence to the nine source crops.
            weights.append((1.4 if not domain else 1.)/(.00024+scales[index,domain]))
        x = torch.stack(xs).float().contiguous(memory_format=LAYOUT)/255
        target = torch.stack(ys).float()/255
        with torch.autocast('cuda',dtype=torch.float16):
            clean_ref = teacher(x[:3]).float()
            prediction = net(x).float()
        target[:3] = .35*target[:3]+.65*clean_ref
        z = captured.pop()
        h,w = z.shape[-2:]
        sy,sx = 16+rng.randint(4),16+rng.randint(4)
        # One random HR phase in each 4x4 cell. Unfold only that phase.
        design = F.unfold(z[:,:,sy-1:h-15,sx-1:w-15].float(),3,stride=4).transpose(1,2)
        d = (target-prediction)[:,:,sy:h-16:4,sx:w-16:4].flatten(2).transpose(1,2)
        ws = x.new_tensor(weights).sqrt()[:,None,None]
        design = torch.cat((design,torch.ones_like(design[:,:,:1])),2)
        design = (design*ws).flatten(0,1)
        d = (d*ws).flatten(0,1)
        gram += (design.T@design).double()
        rhs += (design.T@d).double()
    hook.remove()
    delta = R._solve(gram,rhs,.0004)
    old_w,old_b = last.weight.clone(),last.bias.clone()
    alt = alternate_validation_data(valid)
    best = (-np.inf,0.)
    for gain in [0.,.35,.7,1.]:
        last.weight.copy_(old_w+gain*delta[:-1].T.reshape_as(old_w).float())
        last.bias.copy_(old_b+gain*delta[-1].float())
        c,s = validation(net,valid).mean(0)
        other = validation(net,alt)[:,1].mean()
        score = .75*s+.25*other
        print('readout gain',gain,'clean delta, nominal, alternate',np.round([c-clean_base,s,other],4),flush=True)
        if c-clean_base>=-.65 and score>best[0]+.003:
            best = score,gain
    gain = best[1]
    last.weight.copy_(old_w+gain*delta[:-1].T.reshape_as(old_w).float())
    last.bias.copy_(old_b+gain*delta[-1].float())
    R.save(net,PATH)
    print('selected readout gain',gain,flush=True)


def main():
    stage = int(NEXT.read_text()) if NEXT.exists() else 0
    if stage>len(STAGES):
        print('All stages complete.',flush=True)
        return
    # A retry starts from the same preceding stage, even after an intermediate save.
    start_file = Path(f'work/stage-{stage}-start.pt') if stage else None
    if start_file is not None and not start_file.exists():
        tmp = start_file.with_suffix('.tmp')
        shutil.copyfile(PATH,tmp)
        os.replace(tmp,start_file)
    if stage==len(STAGES):
        # Recover the identical input head if a previous readout call ended
        # after saving its weights but before advancing the stage marker.
        shutil.copyfile(start_file,PATH)
        readout_refinement()
    else:
        train(stage,start_file)
    tmp = NEXT.with_suffix('.tmp')
    tmp.write_text(str(stage+1))
    os.replace(tmp,NEXT)
    if start_file is not None:
        start_file.unlink(missing_ok=True)
    print('Completed stage',stage+1,'of',len(STAGES)+1,flush=True)


if __name__=='__main__':
    main()





