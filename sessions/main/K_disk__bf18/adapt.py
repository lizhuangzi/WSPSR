"""Train and check the x4 source adaptation. Run in the GPU case directory."""
from pathlib import Path
import time

import cv2
import numpy as np
import torch

import resolve as R
from degrade import degrade, _APERTURE

cv2.setNumThreads(1)
SCHEDULE = [
    # updates, peak Adam rate, crop seed, fraction of source-model patches
    (450, 1.15e-4, 101, .67),
    (1300, 8e-5, 201, .75),
    (2100, 6e-5, 202, .75),
    (1250, 5e-5, 301, 10/12),
    (1950, 3.5e-5, 302, 11/12),
]


def profile_degradation(hrs, real):
    profiles = [
        R.profile(real),
        R.profile([degrade(h) for h in hrs]),
        R.profile([R.bicubic(h) for h in hrs]),
    ]
    print('statistic: target, disk, bicubic, disk-minus-target in SE',flush=True)
    for name in profiles[0]:
        obs, model, bic = (prof[name] for prof in profiles)
        se = np.sqrt(obs.var(ddof=1)/len(obs) + model.var(ddof=1)/len(model) + 1e-12)
        print(name,*np.round([obs.mean(),model.mean(),bic.mean(),
                              (model.mean()-obs.mean())/se],3))


def projection_kernels():
    # Keep a common 32 x 32 support so both projections use identical phase.
    source = np.pad(_APERTURE, 12)
    a = np.abs((np.arange(32, dtype=np.float64) - 15.5) / 4)
    cubic = np.where(a < 1, 1.5*a**3 - 2.5*a**2 + 1,
                     np.where(a < 2, -.5*a**3 + 2.5*a**2 - 4*a + 2, 0))
    bic = np.outer(cubic, cubic)
    bic = np.ascontiguousarray(bic / bic.sum(), dtype=np.float32)
    return tuple(torch.from_numpy(k).cuda()[None,None] for k in (source,bic))


def tensor(im):
    return torch.from_numpy(np.ascontiguousarray(im)).to('cuda').permute(2, 0, 1)

def make_checks(hrs, degrader=degrade):
    checks = []
    for hr in hrs:
        bic = R.bicubic(hr)
        src = degrader(hr)
        h, w = bic.shape[:2]
        for fy, fx in [(0.22, 0.30), (0.70, 0.72)]:
            ph, pw = min(104,h), min(104,w)
            y, x = round((h-ph)*fy), round((w-pw)*fx)
            section = (slice(y,y+ph), slice(x,x+pw))
            truth = R.to_t(hr[4*y:4*(y+ph), 4*x:4*(x+pw)])
            checks.append((R.to_t(bic[section]), R.to_t(src[section]), truth))
    return checks

def evaluate(net, checks):
    by_domain = []
    for domain in [0, 1]:
        vals = [R.psnr_y(net(row[domain][None])[0],row[2],border=16) for row in checks]
        by_domain.append(np.array(vals).reshape(-1,2).mean(1))
    return np.asarray(by_domain)

def check_result(net, checks, base):
    val = evaluate(net, checks)
    delta = val - base
    for d, domain in enumerate(['bicubic','source']):
        print(domain, 'mean', round(val[d].mean(),3), 'change',round(delta[d].mean(),3),
              'by scene', np.round(delta[d],2), flush=True)
    return delta


def real_metrics(net, real):
    stats = []
    weights = torch.tensor([.299,.587,.114],device='cuda')[:,None,None]
    for im in real:
        h,w = im.shape[:2]
        ph,pw = min(h,128)//2*2,min(w,128)//2*2
        y,x = (h-ph)//2,(w-pw)//2
        lr = np.ascontiguousarray(im[y:y+ph,x:x+pw])
        sr = net(R.to_t(lr)[None])[0]
        rebuilt = R.to_t(degrade(R.to_img(sr)))
        err = ((rebuilt-R.to_t(lr))*weights).sum(0)[6:-6,6:-6]*255
        lum = (sr.clamp(0,1)*weights).sum(0)[24:-24,24:-24]*255
        stats.append([float(err.abs().mean()),float(err.mean()),float(lum.mean()),
                      float((lum[:,1:]-lum[:,:-1]).abs().mean())])
    return np.asarray(stats)


def aperture_image(hr, radius):
    coord = np.arange(8) - 3.5
    yy,xx = np.meshgrid(coord,coord,indexing='ij')
    kernel = np.zeros((8,8),dtype=np.float32)
    for dy in (np.arange(8)+.5)/8-.5:
        for dx in (np.arange(8)+.5)/8-.5:
            kernel += (xx+dx)**2+(yy+dy)**2 <= radius**2
    filtered = cv2.filter2D(hr.astype(np.float32),-1,kernel/kernel.sum(),
                            borderType=cv2.BORDER_REFLECT)
    return np.ascontiguousarray(filtered[2::4,2::4].round().clip(0,255).astype(np.uint8))


def nearby_scores(net, near):
    result = []
    for rows in near:
        result.append(np.mean([R.psnr_y(net(src[None])[0],truth,border=16)
                               for _,src,truth in rows]))
    print('nearby radii 3.2 and 3.6',np.round(result,3),flush=True)
    return np.array(result)


def edge_asymmetry(imgs):
    ratios = []
    for im in imgs:
        x=R.to_t(im)*255
        y=(x[0]*.299+x[1]*.587+x[2]*.114)[None,None]
        vals=[]
        for z in [y,y.transpose(2,3)]:
            strips=torch.nn.functional.unfold(z,(3,11),stride=(3,3))[0].T.reshape(-1,3,11)
            v=strips.mean(1)
            v=torch.where((v[:,0]>v[:,-1])[:,None],v.flip([1]),v)
            lo=v[:,:2].mean(1)
            hi=v[:,-2:].mean(1)
            span=(hi-lo).clamp_min(1)
            d=v.diff(dim=1)
            valid=((span>65)&(d.abs().sum(1)<1.12*span)&(lo<90)&
                   (d[:,0].abs()<.055*span)&(d[:,-1].abs()<.055*span)&
                   (strips.std(1).mean(1)<.07*span))
            n=((v-lo[:,None])/span[:,None])[valid]
            if len(n)==0:
                continue
            crossings=[]
            for value in (.1,.5,.9):
                i=(n>=value).float().argmax(1).clamp(1,10)
                yl=n.gather(1,(i-1)[:,None])[:,0]
                yr=n.gather(1,i[:,None])[:,0]
                crossings.append(i-1+((value-yl)/(yr-yl).clamp_min(.001)).clamp(0,1))
            a,b,c=crossings
            vals.append(((b-a).clamp_min(.05)/(c-b).clamp_min(.05)).log())
        if vals and sum(map(len,vals))>=15:
            ratios.append(float(torch.cat(vals).median()))
    return np.round(np.quantile(ratios,[.25,.5,.75]),3) if ratios else []


def test_radiometry(hrs):
    print('edge log width ratios: actual',edge_asymmetry(R.targets()),flush=True)
    standard,linear=[],[]
    for h in hrs:
        standard.append(degrade(h))
        x=(h.astype(np.float32)/255)**2.2
        low=cv2.filter2D(x,-1,_APERTURE,borderType=cv2.BORDER_REFLECT)[2::4,2::4]
        linear.append(np.rint(low.clip(0,1)**(1/2.2)*255).astype(np.uint8))
    print('code-space disk',edge_asymmetry(standard),'linear-light approximation',
          edge_asymmetry(linear),flush=True)


def train_stage(net, pairs, steps, rate, seed, source_fraction, patch=40, batch=12):
    rng = np.random.RandomState(seed)
    params = list(net.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=rate)
    ycoef = torch.tensor([.299, .587, .114],device='cuda')[None,:,None,None]
    start = time.monotonic()
    running = []
    projection = seed >= 201
    for step in range(steps):
        lr = rate * (.08 + .92 * .5 * (1 + np.cos(step*np.pi/steps)))
        opt.param_groups[0]['lr'] = lr
        xs, ys = [], []
        for j in range(batch):
            target, bic, src = pairs[rng.randint(len(pairs))]
            source = src if j < round(batch*source_fraction) else bic
            h,w = source.shape[1:]
            y,x = rng.randint(h-patch+1),rng.randint(w-patch+1)
            xs.append(source[:,y:y+patch,x:x+patch])
            ys.append(target[:,4*y:4*(y+patch),4*x:4*(x+patch)])
        xb,yb = torch.stack(xs).float()/255,torch.stack(ys).float()/255
        # A half turn preserves the orientation of a symmetric blur kernel.
        if rng.randint(2):
            xb, yb = xb.flip((-2,-1)), yb.flip((-2,-1))
        if projection and rng.randint(2):
            xb, yb = xb.transpose(2,3), yb.transpose(2,3)
        if projection and rng.randint(2):
            xb, yb = xb.flip((-1,)), yb.flip((-1,))
        with torch.enable_grad():
            output = net(xb)
            diff = (output-yb)[:,:,8:-8,8:-8]
            dy = (diff*ycoef).sum(1)
            loss = .5*diff.abs().mean() + .35*dy.abs().mean() + 1.5*dy.square().mean()
            if projection:
                luminance=(output.clamp(0,1)*ycoef).sum(1,keepdim=True)
                cut=round(batch*source_fraction)
                low=torch.cat([torch.nn.functional.conv2d(z,k,stride=4,padding=14)
                               for z,k in [(luminance[:cut],SOURCE_K),(luminance[cut:],BIC_K)]])
                error=(low-(xb*ycoef).sum(1,keepdim=True))[:,:,5:-5,5:-5]
                loss=loss+.15*(error.abs()-.5/255).clamp_min(0).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1)
        opt.step()
        running.append(loss.detach())
        if step+1 in (25,100) or (step+1)%250==0 or step+1==steps:
            print('step',step+1,'loss',float(torch.stack(running).mean()),'seconds',round(time.monotonic()-start),flush=True)
            running=[]
        if (step+1)%250==0:
            R.save(net,'work/progress.pt')
    opt.zero_grad(set_to_none=True)
    for p in params:
        p.requires_grad_(False)


def tiled(net, im, core=144, halo=28):
    x=R.to_t(im)
    _,h,w=x.shape
    out=torch.empty((3,4*h,4*w),device='cuda')
    for y in range(0,h,core):
        for u in range(0,w,core):
            y0,u0=max(y-halo,0),max(u-halo,0)
            y1,u1=min(y+core,h),min(u+core,w)
            v=net(x[None,:,y0:y1+halo,u0:u1+halo])[0]
            out[:,4*y:4*y1,4*u:4*u1]=v[:,4*(y-y0):4*(y1-y0),4*(u-u0):4*(u1-u0)]
    return out

def audit():
    orig,edited=R.load(),R.load()
    edited.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True),strict=True)
    hlist=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()[38:]]
    stats=[]
    for n,h in enumerate(hlist):
        row=[]
        for im in [R.bicubic(h),degrade(h)]:
            for net in [orig,edited]:
                row.append(R.psnr_y(tiled(net,im),R.to_t(h)))
        print('full image',38+n,np.round(row,4),flush=True)
        stats.append(row)
    stats=np.array(stats)
    print('full means',stats.mean(0),'deltas',np.round(stats[:,1::2]-stats[:,::2],3),flush=True)
    real=[]
    w=torch.tensor([.299,.587,.114],device='cuda')[:,None,None]
    for im in R.targets():
        row=[]
        for net in [orig,edited]:
            output=tiled(net,im)
            lum=(output.clamp(0,1)*w).sum(0)*255
            error=((R.to_t(degrade(R.to_img(output)))-R.to_t(im))*w).sum(0)[4:-4,4:-4]*255
            row += [float(error.abs().mean()),float(error.mean()),float(lum.mean()),
                    float((lum[:,1:]-lum[:,:-1]).abs().mean())]
        real.append(row)
    a=np.array(real)
    print('full target',a.mean(0),'MAE change by image',np.round(a[:,4]-a[:,0],3),flush=True)


def pair(hr):
    return tensor(hr), tensor(R.bicubic(hr)), tensor(degrade(hr))


def scaled_pairs(hrs):
    # Vary the native sharpness and sampling grid of the HR exemplars before
    # generating either kind of LR image. Both labels remain the exact HR.
    extra = []
    for i, hr in enumerate(hrs):
        y, x = (i*3+1) % 7, (i*5+2) % 7
        h = hr[y:,x:]
        scale = (2/3, .75, .85)[i % 3]
        height, width = [int(n*scale)//8*8 for n in h.shape[:2]]
        scaled = cv2.resize(h,(width,height),interpolation=cv2.INTER_AREA)
        extra.append(pair(scaled))
    return extra


def main():
    global SOURCE_K, BIC_K
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(123)
    SOURCE_K, BIC_K = projection_kernels()
    hrs = [np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()]
    checks = make_checks(hrs[38:])
    net = R.load()
    base = evaluate(net,checks)
    print('baseline means',base.mean(1),flush=True)
    real = R.targets()
    raw_real = real_metrics(net,real)
    print('baseline real',raw_real.mean(0),flush=True)
    pairs = [pair(h) for h in hrs[:38]]
    progress = Path('work/next_stage.txt')
    state = Path('work/continue.pt')
    scorefile = Path('work/selection.txt')
    start = int(progress.read_text()) if progress.exists() else 0
    if start == 0:
        profile_degradation(hrs[38:],real)
    best_score = float(scorefile.read_text()) if start else -np.inf
    if start:
        net.load_state_dict(torch.load(state,map_location='cpu',weights_only=True))
    # Bound each call below the GPU runner's per-script limit.
    stop = 3 if start < 3 else len(SCHEDULE)
    if start >= 3:
        test_radiometry(hrs[:38])
        near = [make_checks(hrs[38:],lambda h: aperture_image(h,r)) for r in (3.2,3.6)]
        incumbent = R.load()
        incumbent.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
        best_near = nearby_scores(incumbent,near)
        del incumbent
    for index in range(start,stop):
        steps, rate, seed, fraction = SCHEDULE[index]
        if index == 3 or (index == start and start > 3):
            pairs = pairs + pairs + scaled_pairs(hrs[:38])
        train_stage(net,pairs,steps,rate,seed,fraction,patch=40 if index==0 else 48)
        R.save(net,str(state))
        delta = check_result(net,checks,base)
        if delta[0].mean() < -.65 or (delta[0] < -1.2).sum() >= 3:
            original = R.load().state_dict()
            previous_alpha = 1.
            for alpha in [.88,.75,.60,.45,.30,.15]:
                for key,param in net.state_dict().items():
                    param.lerp_(original[key],1-alpha/previous_alpha)
                delta = check_result(net,checks,base)
                print('tested gain',alpha,flush=True)
                previous_alpha = alpha
                if delta[0].mean() >= -.65 and (delta[0] < -1.2).sum() < 3:
                    break
            del original
        result = real_metrics(net,real)
        print('stage',index,'real',result.mean(0),'per scene change in MAE',
              np.round(result[:,0]-raw_real[:,0],2),flush=True)
        score = delta[1].mean()
        robust = nearby_scores(net,near) if start >= 3 else None
        stable = robust is None or np.all(robust >= best_near-.05)
        if stable and delta[0].mean() >= -.65 and score > best_score:
            R.save(net,'submission/edited.pt')
            best_score = score
            if robust is not None:
                best_near = robust
            scorefile.write_text(str(score))
            print('selected',index,flush=True)
        net.load_state_dict(torch.load(state,map_location='cpu',weights_only=True))
        progress.write_text(str(index+1))
    if stop == len(SCHEDULE):
        audit()
        for path in [progress,state,scorefile,Path('work/progress.pt')]:
            path.unlink(missing_ok=True)
    else:
        print('First block complete. Run adapt.py again to continue.',flush=True)


if __name__ == '__main__':
    main()

