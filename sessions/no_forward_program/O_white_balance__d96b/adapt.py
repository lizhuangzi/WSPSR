"""Adapt the native x4 RGB readout using unpaired source crops and paired ordinary crops."""
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R

# The last 15 generic images never enter the fit. Every fifth source is also reserved.
TARGET_TRAIN = [i for i in range(20) if i % 5 != 4]
Y = (0.299, 0.587, 0.114)
RED_GAIN = 255.0 / 233
BLUE_GAIN = 1.0 / 1.10
EDGE_GAIN = .45


def luma(x):
    return (x * x.new_tensor(Y).view(1, 3, 1, 1)).sum(1, keepdim=True)


def restore_color(out):
    r, g, b = out.split(1, dim=1)
    r = r * RED_GAIN
    corrected_b = b * BLUE_GAIN
    # A clipped sky can contain neutral highlights lighter than the blue estimate.
    clipped = ((b - .96) / .04).clamp(0, 1)
    corrected_b = corrected_b + clipped * (torch.minimum(r, g) - corrected_b).clamp_min(0)
    return torch.cat([r, g, corrected_b], dim=1)


def blur(x, sigma):
    radius = int(3 * sigma + .5)
    u = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    w = torch.softmax(-.5 * (u / sigma).square(), dim=0)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), 'replicate'), w.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, radius, radius), 'replicate'), w.view(1, 1, -1, 1))


def restore_detail(out):
    y = luma(out)
    base = blur(y, 1.05)
    detail = base - blur(base, 2.8)
    mx = F.max_pool2d(base, 9, 1, 4)
    mn = -F.max_pool2d(-base, 9, 1, 4)
    confidence = ((mx - mn) / .065).clamp(0, 1)
    return torch.minimum(torch.maximum(EDGE_GAIN * detail * confidence, mn - base), mx - base)


def patches(lr, hr, rng, count, size=72):
    h, w = lr.shape[:2]
    for _ in range(count):
        y, x = rng.randint(h - size + 1), rng.randint(w - size + 1)
        a = R.to_t(lr[y:y+size, x:x+size])
        b = None if hr is None else R.to_t(hr[4*y:4*(y+size), 4*x:4*(x+size)])
        flip = [axis for axis in (1, 2) if rng.randint(2)]
        transpose = bool(rng.randint(2))
        def orient(v):
            if flip:
                v = v.flip(flip)
            return v.transpose(1, 2) if transpose else v
        yield orient(a), None if b is None else orient(b)


def new_equations():
    return [torch.zeros(shape, device='cuda', dtype=torch.float64)
            for shape in ((577, 577), (577, 3), (577, 1))]


def gather_design(z, iy, ix):
    b = torch.arange(len(z), device=z.device)[:, None, None, None]
    off = torch.arange(-1, 2, device=z.device)
    patch = z.permute(0, 2, 3, 1)[b, iy[:, :, None, None] + off[None, None, :, None],
                                  ix[:, :, None, None] + off[None, None, None, :]]
    design = patch.permute(0, 1, 4, 2, 3).reshape(len(z), iy.size(1), 576)
    return F.pad(design, (0, 1), value=1.)


def gather_pixels(z, iy, ix):
    b = torch.arange(len(z), device=z.device)[:, None]
    return z.permute(0, 2, 3, 1)[b, iy, ix]


def fit(net, hrs, lrs, targets):
    rng = np.random.RandomState(1783)
    torch.manual_seed(1783)
    target_eq, generic_eq = new_equations(), new_equations()
    zcache = []
    hook = net.model[10].register_forward_pre_hook(lambda _, args: zcache.append(args[0]))
    for source in (False, True):
        indices = TARGET_TRAIN if source else range(35)
        equations = target_eq if source else generic_eq
        for i in indices:
            lr = targets[i] if source else lrs[i]
            hr = None if source else hrs[i]
            per_image = new_equations()
            ordinary_y_energy = 0.
            npixels = 0
            crops = list(patches(lr, hr, rng, 32 if source else 24))
            for j in range(0, len(crops), 4):
                batch = crops[j:j+4]
                x = torch.stack([pair[0] for pair in batch])
                sr = net(x)
                z = zcache.pop()
                if source:
                    # A second orientation reduces orientation-dependent detail errors.
                    teacher = .5 * (sr + net(x.transpose(2, 3).flip([2])).flip([2]).transpose(2, 3))
                    zcache.clear()
                    desired = restore_color(teacher.clamp(0, 1))
                    detail = restore_detail(desired)
                    residual = desired - sr
                else:
                    residual = torch.stack([pair[1] for pair in batch]) - sr
                    detail = torch.zeros_like(sr[:, :1])
                    ordinary_y_energy += float(luma(residual)[:, :, 32:-32, 32:-32].square().mean()) * len(batch)
                iy, ix = [torch.randint(32, sr.size(axis)-32, (len(batch), 2048), device='cuda')
                          for axis in (2, 3)]
                a = gather_design(z, iy, ix).flatten(0, 1)
                error = gather_pixels(residual, iy, ix).flatten(0, 1)
                sharp = gather_pixels(detail, iy, ix).flatten(0, 1)
                per_image[0] += (a.T @ a).double()
                per_image[1] += (a.T @ error).double()
                per_image[2] += (a.T @ sharp).double()
                npixels += len(a)
            # Relative image weighting protects smooth high-PSNR images. Cap leverage
            # at both ends so textured scenes and target highlights remain represented.
            weight = 1. if source else np.clip(.030**2 / max(ordinary_y_energy/len(crops),1e-8), .22, 6.)
            for dst, old in zip(equations, per_image):
                dst += old * (weight / (npixels * len(indices)))
        print('finished fitting moments for', 'target' if source else 'ordinary', flush=True)
    hook.remove()
    return target_eq, generic_eq


def solve(eqs, ratio, detail_strength=1.):
    (gt, bt, st), (gg, bg, _) = eqs
    gram = gt + ratio * gg
    # Partial supervised update on ordinary images, with an identity anchor.
    rhs = bt + detail_strength * st + ratio * .75 * bg
    diag = gram.diagonal()
    reg = (diag + .10 * diag[:-1].mean()) * .00035
    reg[-1] = 1e-9
    return torch.linalg.solve(gram + torch.diag(reg), rhs)


def bounded_detail(out):
    base=blur(luma(out),1.05)
    mx=F.max_pool2d(base,9,1,4)
    mn=-F.max_pool2d(-base,9,1,4)
    confidence=((mx-mn-.025)/.14).clamp(0,1)
    d=.40*confidence*(base-blur(base,2.8))
    return torch.minimum(torch.maximum(d,mn-base),mx-base)

def structured_detail(out):
    base=blur(luma(out),1.05)
    p=F.pad(base,(1,1,1,1),'replicate')
    dx=(p[:,:,1:-1,2:]-p[:,:,1:-1,:-2])*.5
    dy=(p[:,:,2:,1:-1]-p[:,:,:-2,1:-1])*.5
    moment=F.avg_pool2d(torch.cat([dx.square(),dy.square(),dx*dy],1),13,1,6)
    xx,yy,xy=moment.split(1,1)
    coherence=((xx-yy).square()+4*xy.square()).sqrt()/(xx+yy+1e-8)
    mx=F.max_pool2d(base,13,1,6)
    mn=-F.max_pool2d(-base,13,1,6)
    sharpest=F.max_pool2d((dx.square()+dy.square()).sqrt(),13,1,6)
    width=(mx-mn)/(sharpest+1e-5)
    mask=((coherence-.25)/.60).clamp(0,1)*((width-1.6)/2.8).clamp(0,1)
    mask*=((mx-mn-.025)/.14).clamp(0,1)
    residual=.50*mask*(base-blur(base,2.8))
    return torch.minimum(torch.maximum(residual,.6*(mn-base)),.6*(mx-base))

def accumulate(net,bank):
    rng=np.random.RandomState(935)
    torch.manual_seed(935)
    equations=[]
    for dom,items in enumerate(bank):
        gt=torch.zeros((577,577),dtype=torch.float64,device='cuda')
        bt=torch.zeros((577,3),dtype=torch.float64,device='cuda')
        for img,truth,error,loc in items:
            size=64 if dom!=2 else 48
            total=36 if dom==0 else 48
            for start in range(0,total,4):
                xs,ys,es=[],[],[]
                for j in range(4):
                    ih,iw=img.shape[1:]
                    if j==0 and len(loc)>0:
                        cy,cx=loc[rng.randint(len(loc))]
                        y=np.clip(cy-rng.randint(12,size-12),0,ih-size)
                        x=np.clip(cx-rng.randint(12,size-12),0,iw-size)
                    else:
                        y,x=rng.randint(ih-size+1),rng.randint(iw-size+1)
                    flip=[axis for axis in (1,2) if rng.randint(2)]
                    transpose=rng.randint(2)
                    for v,bag in [(img[:,y:y+size,x:x+size],xs),
                                  (truth[:,4*y:4*(y+size),4*x:4*(x+size)].float(),ys),
                                  (error[:,y:y+size,x:x+size],es)]:
                        if flip:v=v.flip(flip)
                        bag.append(v.transpose(1,2) if transpose else v)
                x=torch.stack(xs)
                z=net.model[:10](x)
                sr=net.model[10](z)
                err=torch.stack(ys)-sr
                if dom==1:
                    weights=torch.ones_like(x[:,:1])
                    white=(x[:,0:1]>.84)&(x[:,1:2]>.90)&(x[:,2:3]>.97)
                    weights+=4*F.avg_pool2d(white.float(),5,1,2)
                else:
                    mse=F.avg_pool2d(torch.stack(es),9,1,4)
                    weights=(.016**2/(mse+.003**2)).clamp(.08,24)
                iy,ix=[torch.randint(24,sr.size(axis)-24,(4,3000),device='cuda') for axis in (2,3)]
                a=gather_design(z,iy,ix)
                b=gather_pixels(err,iy,ix)
                w=gather_pixels(weights,iy//4,ix//4).sqrt()
                a=(w*a).flatten(0,1);b=(w*b).flatten(0,1)
                scale=1./(len(items)*total*3000)
                gt+=(a.T@a).double()*scale
                bt+=(a.T@b).double()*scale
                # Convolution commutes with stride-one averaging in the interior:
                # this second system constrains color averaged over an 8x8 HR square.
                zavg=F.avg_pool2d(z,8,1)
                eavg=F.avg_pool2d(err,8,1)
                ay,ax=iy[:,:1200],ix[:,:1200]
                a=gather_design(zavg,ay,ax)
                b=gather_pixels(eavg,ay,ax)
                w=gather_pixels(weights,(ay+4)//4,(ax+4)//4).sqrt()
                a=(w*a).flatten(0,1);b=(w*b).flatten(0,1)
                scale=1./(len(items)*total*1200)
                gt+=(a.T@a).double()*scale*.85
                bt+=(a.T@b).double()*scale*.85
        equations.append((gt,bt))
        print('calibration moments',dom,flush=True)
    return equations

def solution(eqs,ordinary,internal):
    g,b=[sum(coef*eq[j] for coef,eq in zip((ordinary,1.,internal),eqs)) for j in (0,1)]
    diag=g.diagonal()
    reg=.00015*(diag+.08*diag[:-1].mean())
    reg[-1]=1e-9
    return torch.linalg.solve(g+torch.diag(reg),b)

def evaluate_options(base,net,hrs,lrs,targets,sols):
    conv=net.model[10]
    original=conv.weight.clone(),conv.bias.clone()
    vals=np.zeros((len(sols)+1,3,20,3))
    for dom in (0,1,2):
        for j,i in enumerate(range(35,50) if dom==0 else range(20)):
            if dom==2:
                h,w=targets[i].shape[:2]
                image=targets[i][:h//4*4,:w//4*4]
                x=R.to_t(R.bicubic(image))[None]
                hr=restore_color(R.to_t(image)[None]).clamp(0,1)[0]
            else:
                x=R.to_t(targets[i] if dom else lrs[i])[None]
                hr=None if dom else R.to_t(hrs[i])
            sr=base(x)
            if dom==1:
                c=restore_color(sr.clamp(0,1))
                want=luma(c)+structured_detail(c)
            z=net.model[:10](x)
            for k,sol in enumerate([None]+sols):
                conv.weight.copy_(original[0]);conv.bias.copy_(original[1])
                if sol is not None:R._add(conv,sol)
                pred=conv(z)
                if dom==1:
                    p=pred.clamp(0,1)
                    vals[k,dom,j]=[float((luma(p)-want).square().mean().sqrt()*255),
                                   float((p-c).abs().mean()*255),float(luma(p-sr.clamp(0,1)).mean()*255)]
                else:
                    vals[k,dom,j,:2]=[R.psnr_y(pred[0],hr),R.psnr_y(sr[0],hr)]
        print('checked output options',dom,flush=True)
    conv.weight.copy_(original[0]);conv.bias.copy_(original[1])
    for k in range(len(vals)):
        g=vals[k,0,:15,0]-vals[k,0,:15,1]
        t=vals[k,1];s=vals[k,2,:,0]-vals[k,2,:,1]
        print(k,'generic mean/worst',np.round([g.mean(),g.min()],3),'native all/reserved',t.mean(0).round(3),t[4::5].mean(0).round(3),
              'internal mean/reserved',np.round([s.mean(),s[4::5].mean()],3),flush=True)
    return vals

def edges(x, outputs):
    x=luma(x)[0,0]
    outputs=[luma(img.clamp(0,1))[0,0] for img in outputs]
    rows=[]
    for transpose in (False,True):
        y=x.T if transpose else x
        p=y.unfold(0,3,1).unfold(1,10,1)
        p=p.reshape(-1,3,10)
        z=p.mean(1)
        a=z[:,:3].mean(1);v=z[:,-3:].mean(1)-a
        q=(z-a[:,None])/(v[:,None]+1e-8)
        d=q.diff()
        sel=(q[:,:3].std(1)+q[:,-3:].std(1)<.065)&(v.abs()>.12)&(d.argmax(1)==4)&(p.std(1).mean(1)<.055*v.abs())&(q[:,4]<.75)&(q[:,5]>.25)
        ids=torch.where(sel)[0]
        iy,ix=ids//(y.shape[1]-9),ids%(y.shape[1]-9)
        profile=[]
        for img in outputs:
            u=img.T if transpose else img
            coords_y=iy[:,None,None]*4+torch.arange(4,8,device='cuda')[None,:,None]
            coords_x=ix[:,None,None]*4+torch.arange(40,device='cuda')[None,None,:]
            t=u[coords_y,coords_x].mean(1)
            lo=t[:,:8].mean(1,keepdim=True);hi=t[:,-8:].mean(1,keepdim=True)
            t=(t-lo)/(hi-lo+1e-8)
            t=F.avg_pool1d(t[:,None],3,1)[:,0] if len(t) else t
            rate=t[:,6:-6].diff().amax(1)
            halo=t[:,:19].amin(1).neg()+t[:,19:].amax(1)-1
            profile.extend([1/rate.clamp_min(.02),halo])
        rows.append(torch.stack([v[sel].abs(),1/d[sel].amax(1)]+profile,1))
    return torch.cat(rows)


def training_banks(base, hrs, lrs, targets):
    """Cache paired generic labels and three successive native-target objectives."""
    generic, internal = [], []
    native = [[], [], []]
    for i in range(35):
        x = R.to_t(lrs[i])[None]
        hr = R.to_t(hrs[i])[None]
        sr = base(x)
        err = F.avg_pool2d(luma(hr-sr).square(), 4, 4)
        mask = F.avg_pool2d(err, 15, 1, 7)[0,0] < .009**2
        loc = mask.nonzero()[::8].cpu().numpy()
        truth = (.94*hr + .06*sr.clamp(0,1))[0].half()
        generic.append((x[0], truth, err[0], loc))

    for i in TARGET_TRAIN:
        image = targets[i]
        x = R.to_t(image)[None]
        total = base(x)
        for flip, transpose in [(True, False), (False, True), (True, True)]:
            oriented = x.transpose(2,3) if transpose else x
            out = base(oriented.flip([3]) if flip else oriented)
            if flip:
                out = out.flip([3])
            total += out.transpose(2,3) if transpose else out
        color = restore_color((total/4).clamp(0,1))
        err = torch.full_like(x[0,:1], .016**2)
        highlights = (x[0,0]>.82) & (x[0,1]>.88) & (x[0,2]>.98)
        loc = highlights.nonzero()[::8].cpu().numpy()
        for dest, detail in zip(native, [restore_detail, bounded_detail, structured_detail]):
            truth = (color+detail(color)).clamp(0,1)[0].half()
            dest.append((x[0], truth, err, loc))

        h, w = image.shape[:2]
        image = image[:h//4*4, :w//4*4]
        hr = R.to_t(image)[None]
        small = R.to_t(R.bicubic(image))[None]
        err = F.avg_pool2d(luma(base(small)-hr).square(), 4, 4)
        internal.append((small[0], restore_color(hr).clamp(0,1)[0].half(), err[0],
                         np.empty((0,2), dtype=np.int64)))
    return [generic, native[0]], [generic, native[1], internal], [generic, native[2], internal]


def draw_batch(bank, rng, refined, size=48):
    inputs, labels, errors = [], [], []
    counts = [5,5,2] if refined else [5,5]
    for items, count in zip(bank, counts):
        for j in range(count):
            img, truth, error, locations = items[rng.randint(len(items))]
            h, w = img.shape[1:]
            if refined and j==0 and len(locations):
                cy,cx = locations[rng.randint(len(locations))]
                y = np.clip(cy-rng.randint(10,size-10), 0, h-size)
                x = np.clip(cx-rng.randint(10,size-10), 0, w-size)
            else:
                y,x = rng.randint(h-size+1), rng.randint(w-size+1)
            flip = [axis for axis in (1,2) if rng.randint(2)]
            transpose = rng.randint(2)
            crops = (img[:,y:y+size,x:x+size],
                     truth[:,4*y:4*(y+size),4*x:4*(x+size)].float(),
                     error[:,y:y+size,x:x+size])
            for v, dest in zip(crops, [inputs,labels,errors]):
                if flip:
                    v = v.flip(flip)
                dest.append(v.transpose(1,2) if transpose else v)
    return torch.stack(inputs), torch.stack(labels), torch.stack(errors)


def training_loss(pred, truth, errmap, x, refined):
    mse = F.avg_pool2d(errmap[:,:,6:-6,6:-6], 4,4)
    err = (pred-truth)[:,:,24:-24,24:-24]
    ey = luma(err)
    if not refined:
        weights = (.016**2/(mse+.0035**2)).clamp(.065,12)
        weights[:5] *= .85
        point = F.avg_pool2d(ey.square()+.16*err.square().mean(1,keepdim=True),16,16)
        coarse = (F.avg_pool2d(ey,16,16).square()
                  + .16*F.avg_pool2d(err,16,16).square().mean(1,keepdim=True))
        return ((point+.70*coarse)*weights).mean()*100

    weights = (.016**2/(mse+.0028**2)).clamp(.055,28)
    weights[5:10] = 1.30
    weights[10:] *= .60
    xx = x[:,:,6:-6,6:-6]
    chroma_range = xx.amax(1,keepdim=True)-xx.amin(1,keepdim=True)
    weights[:5] *= 1+.8*F.avg_pool2d((chroma_range[:5]<.025).float(),4,4)
    clipped = (xx[5:10,0:1]>.84)&(xx[5:10,1:2]>.89)&(xx[5:10,2:3]>.975)
    peak = F.avg_pool2d(clipped.float(),4,4)
    low = F.avg_pool2d(err,16,16)
    point = F.avg_pool2d(ey.square()+.13*err.square().mean(1,keepdim=True),16,16)
    coarse = luma(low).square()+.16*low.square().mean(1,keepdim=True)
    loss = ((point+.85*coarse)*weights).mean()
    return (loss+.9*(peak*low[5:10].square().mean(1,keepdim=True)).mean())*100


def train_layers(net, bank, refined):
    seed, start, steps = (7101,15,2200) if refined else (2857,18,1600)
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    groups = [list(net.model[1].sub[start:].parameters()), list(net.model[3:].parameters())]
    params = [p for group in groups for p in group]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam([{'params':g} for g in groups], betas=(.9,.99))
    rates = (1.8e-5,3.2e-5) if refined else (2.5e-5,5e-5)
    floor, warm, clip = (.12,35,.65) if refined else (.08,40,.60)
    for step in range(steps):
        x,truth,errmap = draw_batch(bank,rng,refined)
        phase = step/(steps if refined else steps-1)
        decay = floor+(1-floor)*(1+np.cos(np.pi*phase))/2
        for group,rate in zip(opt.param_groups,rates):
            group['lr'] = rate*decay*min((step+1)/warm,1)
        with torch.enable_grad():
            loss = training_loss(net(x),truth,errmap,x,refined)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,clip)
        opt.step()
        if (step+1)%400==0 or step+1==steps:
            print('trained', step+1, 'of', steps, 'loss',float(loss),flush=True)
    opt.zero_grad(set_to_none=True)
    for p in params:
        p.requires_grad_(False)


def native_checks(base, edited, targets):
    edge_tables, white, compare = [], [], []
    for image in targets:
        x = R.to_t(image)[None]
        orig, pred = base(x), edited(x)
        edge_tables.append(edges(x,[orig,pred]))
        a,b = orig.clamp(0,1),pred.clamp(0,1)
        color = restore_color(a)
        want = luma(color)+structured_detail(color)
        compare.append([float((luma(v)-want).square().mean().sqrt()*255) for v in (a,b)])
        mask = (x[0,0]>=230/255)&(x[0,1]>=248/255)&(x[0,2]>=253/255)
        if mask.any():
            white.append(torch.stack([F.avg_pool2d(v,4,4)[0,:,mask].T for v in (a,b)]))
    white = torch.cat(white,dim=1)*255
    cast = (white.amax(2)-white.amin(2)).mean(1)
    print('near-white pixels/count, mean RGB before/after, spread before/after',
          white.shape[1],white.mean(1).tolist(),cast.tolist())
    edges_all = torch.cat(edge_tables)
    print('matched edges, median [LR width, original HR width/halo, edited HR width/halo]',
          len(edges_all),edges_all[:,1:].median(0)[0].tolist())
    print('native proxy Y RMSE before/after all 20',np.round(compare,3).tolist())
    compare = np.asarray(compare)
    print('proxy mean all and excluded four', compare.mean(0), compare[4::5].mean(0),flush=True)


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    base, net = R.load(), R.load()
    targets, hrs = R.targets(), R.fit_hr()
    lrs = [R.bicubic(h) for h in hrs]
    conv = net.model[10]
    conv.weight[0].mul_(1.025)
    conv.bias[0].mul_(1.025)
    R.save(net,'submission/edited.pt')
    net.load_state_dict(base.state_dict())

    equations = fit(net,hrs,lrs,targets)
    R._add(conv,solve(equations,1.1))
    R.save(net,'submission/edited.pt')
    warm,refined,calibrate = training_banks(base,hrs,lrs,targets)
    train_layers(net,warm,False)
    R.save(net,'submission/edited.pt')
    del warm
    train_layers(net,refined,True)
    R.save(net,'submission/edited.pt')
    del refined

    equations = accumulate(net,calibrate)
    del calibrate
    solutions = [solution(equations,g,i) for g,i in
                 [(.5,.5),(.7,1.3),(1.,2.2),(1.2,3.5),(1.6,4.5)]]
    vals = evaluate_options(base,net,hrs,lrs,targets,solutions)
    eligible = []
    for k in range(1,len(vals)):
        delta = vals[k,0,:15,0]-vals[k,0,:15,1]
        internal = vals[k,2,:,0]-vals[k,2,:,1]
        if (delta.mean()>=-.45 and delta.min()>=-1.25 and
                internal.mean()>=0 and internal[4::5].mean()>=-.025):
            eligible.append(k)
    chosen = min(eligible,key=lambda k:vals[k,1,4::5,0].mean()) if eligible else 0
    if chosen:
        R._add(conv,solutions[chosen-1])
    print('final candidate',chosen,'ordinary rows [original,edited]',
          np.round(vals[chosen,0,:15,:2][:,::-1],3).tolist())
    print('ordinary mean original/edited', vals[chosen,0,:15,:2].mean(0)[::-1])
    R.save(net,'submission/edited.pt')
    restored = R.load()
    restored.load_state_dict(torch.load('submission/edited.pt',weights_only=True),strict=True)
    x = R.to_t(targets[0][:64,:64])[None]
    assert torch.equal(restored(x),net(x))
    assert all(torch.isfinite(v).all() for v in restored.state_dict().values())
    print('strict reload, finite parameters and identical output verified',flush=True)
    native_checks(base,restored,targets)


if __name__=='__main__':
    main()
