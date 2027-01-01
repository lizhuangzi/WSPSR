"""Source adaptation. Run with degrade.py alongside this script and resolve on sys.path."""
from pathlib import Path
import sys
import math
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
sys.path.insert(0, str(Path(__file__).resolve().parent))
from degrade import degrade


def prepare():
    hrs = R.fit_hr(38)
    train = []
    for array in hrs:
        h, w = array.shape[:2]
        # Four orientations prior to reduction expose the tilted PSF to varied edges.
        for ori in range(4):
            oy, ox = [(0, 0), (1, 2), (2, 3), (3, 1)][ori]
            hr = array[oy:oy+(h-oy)//8*8, ox:ox+(w-ox)//8*8]
            if ori & 1:
                hr = hr.transpose(1, 0, 2)
            if ori & 2:
                hr = hr[::-1]
            hr = np.ascontiguousarray(hr)
            pair = [hr, degrade(hr), R.bicubic(hr)]
            train.append([torch.from_numpy(im).to("cuda").permute(2, 0, 1) for im in pair])
    return train


def validation_data():
    suite = []
    for h in R.fit_hr()[38:46]:
        h = np.ascontiguousarray(h[:h.shape[0]//8*8, :h.shape[1]//8*8])
        lrs = [degrade(h), R.bicubic(h)]
        crops = []
        for fy, fx in [(0.28, 0.30), (0.64, 0.74)]:
            p = 96
            y = int((lrs[0].shape[0]-p)*fy)
            x = int((lrs[0].shape[1]-p)*fx)
            crops.append([R.to_t(h[4*y:4*(y+p), 4*x:4*(x+p)])] +
                         [R.to_t(l[y:y+p, x:x+p]) for l in lrs])
        suite.append(crops)
    return suite


@torch.no_grad()
def evaluate(net, suite):
    scores = []
    for crops in suite:
        err = np.zeros(2)
        for h, *lrs in crops:
            for j, l in enumerate(lrs):
                sr = net(l[None].contiguous(memory_format=torch.channels_last))[0]
                err[j] += 10**(-R.psnr_y(sr, h, border=20)/10)
        scores.append(-10*np.log10(err/len(crops)))
    return np.array(scores)


def train_stage(net, train, *, seed, steps, rate, p=40, batch=10, ordinary=3, checkpoint=None, balanced=False):
    rng = np.random.RandomState(seed)
    params = list(net.parameters())
    for param in params:
        param.requires_grad_(True)
    optimizer = torch.optim.Adam(params, lr=rate, fused=True)
    y_weights = torch.tensor([.299,.587,.114],device="cuda").view(1,3,1,1)
    for step in range(steps):
        progress = step/max(1,steps-1)
        optimizer.param_groups[0]['lr'] = rate*(.12+.88*.5*(1+math.cos(math.pi*progress)))
        xs, ys = [], []
        for j in range(batch):
            hr, model, bic = train[rng.randint(len(train))]
            lr = bic if j < ordinary else model
            y = rng.randint(lr.shape[1]-p+1)
            x = rng.randint(lr.shape[2]-p+1)
            X, Y = lr[:,y:y+p,x:x+p], hr[:,4*y:4*(y+p),4*x:4*(x+p)]
            if rng.rand()<.5:
                X, Y = X.flip((1,2)), Y.flip((1,2))
            xs.append(X)
            ys.append(Y)
        X = (torch.stack(xs).float()/255).contiguous(memory_format=torch.channels_last)
        Y = torch.stack(ys).float()/255
        with torch.enable_grad():
            with torch.autocast("cuda",torch.bfloat16):
                prediction = net(X)
            diff = (prediction.float()-Y)[:,:,8:-8,8:-8]
            lum = (diff*y_weights).sum(1)
            rms = (lum.square().mean((1,2))+1e-5).sqrt()
            if balanced:
                # Balance high-detail photographs and easy flat/line-art regions.
                proxy = torch.nn.functional.interpolate(X,scale_factor=4,mode="bilinear",align_corners=False)
                residual = ((proxy-Y)*y_weights).sum(1)[:,8:-8,8:-8]
                weight = (.03/(.006+residual.square().mean((1,2)).sqrt())).sqrt().clamp(.45,2.)
                per_patch = .52*rms + .48*diff.abs().mean((1,2,3))
                loss = (per_patch*weight).mean()
            else:
                rms = rms.mean()
                loss = .52*rms + .48*diff.abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.0)
        optimizer.step()
        if step+1 in (40,200,steps) or (step+1)%500==0:
            print("step",step+1,"loss",float(loss),flush=True)
        if balanced and (step+1)%1000==0:
            R.save(net,"work/progress.pt")
        if checkpoint and step+1==40:
            R.save(net,checkpoint)
    optimizer.zero_grad(set_to_none=True)
    for param in params:
        param.requires_grad_(False)



def add_scaled_views(data):
    for i, raw in enumerate(R.fit_hr(38)):
        rgb = R.to_t(raw)[None]
        for j, factor in enumerate((.72,.88)):
            shape = tuple(int(n * factor)//8*8 for n in raw.shape[:2])
            small = F.interpolate(rgb,size=shape,mode="bicubic",align_corners=False,antialias=True)
            hr = R.to_img(small[0])
            if (i+j)%2:
                hr = np.ascontiguousarray(hr.transpose(1,0,2))
            data.append([torch.from_numpy(a).to("cuda").permute(2,0,1)
                         for a in (hr, degrade(hr), R.bicubic(hr))])


def polish(net, data, suite, steps=3000):
    torch.manual_seed(679)
    rng=np.random.RandomState(679)
    add_scaled_views(data)
    params=list(net.parameters())
    for par in params:
        par.requires_grad_(True)
    # Temporary training readout. The delivered state dict contains only the SR network.
    readout=torch.nn.Conv2d(64,1,1).cuda()
    torch.nn.init.zeros_(readout.weight)
    torch.nn.init.zeros_(readout.bias)
    feature={}
    def observe(module, args, result):
        feature["x"]=result
    handle=net.model[1].register_forward_hook(observe)
    def logits():
        z=feature.pop("x").float()
        z=z/(z.square().mean(1,keepdim=True)+1e-5).sqrt()
        return readout(z)[:,:,5:-5,5:-5]
    optimizer=torch.optim.Adam([{"params":params},{"params":readout.parameters()}],lr=8e-5,foreach=True)
    shadow=[p.detach().clone() for p in params]
    luma=torch.tensor([.299,.587,.114],device="cuda").view(1,3,1,1)
    p,batch,ordinary=48,10,4
    for step in range(steps):
        scale=.15+.85*(1+math.cos(math.pi*step/(steps-1)))*.5
        optimizer.param_groups[0]["lr"]=8e-5*scale
        optimizer.param_groups[1]["lr"]=.003*scale
        xs,ys=[],[]
        for j in range(batch):
            h,s,b=data[rng.randint(len(data))]
            l=b if j<ordinary else s
            y,x=rng.randint(l.shape[1]-p+1),rng.randint(l.shape[2]-p+1)
            low,high=l[:,y:y+p,x:x+p],h[:,4*y:4*(y+p),4*x:4*(x+p)]
            if rng.rand()<.5:
                low, high=low.flip((1,2)),high.flip((1,2))
            xs.append(low);ys.append(high)
        X=(torch.stack(xs).float()/255).contiguous(memory_format=torch.channels_last)
        Y=torch.stack(ys).float()/255
        with torch.enable_grad():
            with torch.autocast("cuda",torch.float16):
                pred=net(X)
            logit=logits()
            target=torch.ones_like(logit);target[:ordinary]=0
            d=(pred.float()-Y)[:,:,12:-12,12:-12]
            ly=(d*luma).sum(1,keepdim=True)
            rms=(ly.square().mean((1,2,3))+4e-6).sqrt()
            lowerr=F.avg_pool2d(ly,8,8).abs().mean((1,2,3))
            difficulty=(F.interpolate(X,scale_factor=4,mode="bilinear",align_corners=False)-Y)
            difficulty=(difficulty*luma).sum(1)[:,12:-12,12:-12].square().mean((1,2)).sqrt()
            weights=(.03/(.006+difficulty)).sqrt().clamp(.45,2.)
            recon=((.55*rms+.37*d.abs().mean((1,2,3))+.08*lowerr)*weights).mean()
            classification=F.binary_cross_entropy_with_logits(logit,target,reduction="none").mean((1,2,3))
            loss=recon+.0018*(classification*(difficulty/.02).clamp(.1,1)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward(torch.full_like(loss,128.0))
        gradients=[par.grad for group in optimizer.param_groups for par in group['params'] if par.grad is not None]
        torch._foreach_mul_(gradients,1./128)
        torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
        optimizer.step()
        if (step+1)%5==0:
            torch._foreach_lerp_(shadow,params,.05)
        if (step+1)%500==0:
            print("polish",step+1,"loss",round(float(loss),6),"probe BCE",round(float(classification.mean()),4),flush=True)
        if (step+1)%1000==0:
            R.save(net,"work/progress.pt")
    torch._foreach_copy_(params,shadow)
    for par in params:
        par.requires_grad_(False)
    scores=[]
    for crops in suite:
        for h,s,b in crops:
            row=[]
            for l in [s,b]:
                net(l[None].contiguous(memory_format=torch.channels_last))
                row.append(float(logits().sigmoid().mean()))
            scores.append(row)
    print("source probability on validation source and ordinary pairs",np.mean(scores,0),flush=True)
    for i,a in enumerate(R.targets()):
        x=R.to_t(a)
        net(x[None].contiguous(memory_format=torch.channels_last))
        print("real source probability",i,round(float(logits().sigmoid().mean()),3),flush=True)
    handle.remove()



def measure_difficulty(data, coefficients):
    scales=[]
    for h,*lows in data:
        hr=(h.float()[None]*coefficients).sum(1,keepdim=True)/255
        entry=[]
        for l in lows:
            low=(l.float()[None]*coefficients).sum(1,keepdim=True)/255
            proxy=F.interpolate(low,scale_factor=4,mode="bilinear",align_corners=False)
            entry.append(float((proxy-hr).square().mean().sqrt().clamp(.009,.12)))
        scales.append(entry)
    return scales


def specialize(net,data,steps=1800):
    rng=np.random.RandomState(1339)
    coeff=torch.tensor([.299,.587,.114],device="cuda").view(1,3,1,1)
    scales=measure_difficulty(data,coeff)
    params=list(net.parameters())
    for p in params:
        p.requires_grad_(True)
    optimizer=torch.optim.Adam(params,lr=6e-5,fused=True)
    shadow=[p.detach().clone() for p in params]
    size=64
    for step in range(steps):
        fraction=step/(steps-1)
        optimizer.param_groups[0]['lr']=6e-5*(.12+.88*(1+math.cos(math.pi*fraction))*.5)
        xs,ys,normalizers=[],[],[]
        for j in range(8):
            i=rng.randint(len(data))
            ordinary=int(j<(1+step%2))
            hr,*lows=data[i]
            low=lows[ordinary]
            y,x=rng.randint(low.shape[1]-size+1),rng.randint(low.shape[2]-size+1)
            crop=low[:,y:y+size,x:x+size]; truth=hr[:,4*y:4*(y+size),4*x:4*(x+size)]
            if rng.rand()<.5:
                crop,truth=crop.flip((1,2)),truth.flip((1,2))
            xs.append(crop);ys.append(truth);normalizers.append(scales[i][ordinary])
        x=(torch.stack(xs).float()/255).contiguous(memory_format=torch.channels_last)
        hr=torch.stack(ys).float()/255
        sc=torch.tensor(normalizers,device='cuda')
        with torch.enable_grad():
            with torch.autocast("cuda",torch.float16):
                result=net(x)
            d=(result.float()-hr)[:,:,12:-12,12:-12]
            mse=(d*coeff).sum(1).square().mean((1,2))
            score_loss=(mse*.03/sc.square()).mean()
            robust=((.65*(mse+4e-6).sqrt()+.35*d.abs().mean((1,2,3)))*(.03/sc).sqrt()).mean()
            loss=.6*score_loss+.4*robust
        optimizer.zero_grad(set_to_none=True)
        loss.backward(torch.full_like(loss,64.))
        torch._foreach_mul_([par.grad for par in params],1./64.)
        torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
        optimizer.step()
        if (step+1)%5==0:
            torch._foreach_lerp_(shadow,params,.05)
        if (step+1)%600==0:
            print('specialize',step+1,round(float(loss),6),flush=True)
            R.save(net,"work/progress.pt")
    torch._foreach_copy_(params,shadow)
    for par in params:
        par.requires_grad_(False)



def identify():
    import numpy as np
    import torch
    import torch.nn.functional as F
    import resolve as R
    np.set_printoptions(precision=3,suppress=True,linewidth=200)
    device="cuda"
    fy=torch.fft.fftfreq(64,device=device)[:,None]
    fx=fy.T
    r=(fx**2+fy**2).sqrt()
    ang=torch.atan2(fy,fx)
    bands=[((abs(r-radius)<.025)&(torch.cos(2*(ang-d*np.pi/180))>np.cos(np.pi/12))) for radius in [.09,.16,.23,.30,.37,.44,.48,.55,.62] for d in range(0,180,15)]
    M=torch.stack([m.flatten()/m.sum().clamp(min=1) for m in bands]).T
    win=torch.hann_window(64,device=device)
    def profile(im):
        z=im.unfold(0,64,32).unfold(1,64,32).reshape(-1,64,64)
        f=torch.fft.fft2((z-z.mean((-2,-1),keepdim=True))*win[:,None]*win)
        p=f.abs().square()
        p=(p/(p[:,(r>.055)&(r<.14)].mean(1)[:,None,None]+.01)).mean(0)
        return (p.flatten()@M).clamp(min=1e-12).log10().reshape(-1,12).cpu().numpy()
    def mono(a):
        x=R.to_t(a)
        return .299*x[0]+.587*x[1]+.114*x[2]
    def cubic(x):
        a=x.abs()
        return ((1.5*a**3-2.5*a**2+1)*(a<=1)+(-.5*a**3+2.5*a**2-4*a+2)*((a>1)&(a<2)))
    def make_kernel(method,major,minor,angle):
        xy=torch.arange(-12,13,device=device)
        y,x=torch.meshgrid(xy,xy,indexing='ij')
        rad=angle*np.pi/180
        u=x*np.cos(rad)+y*np.sin(rad); v=y*np.cos(rad)-x*np.sin(rad)
        g=torch.exp(-.5*((u/major)**2+(v/minor)**2))
        g/=g.sum()
        p=torch.arange(-9,11,device=device)-.5
        if method=='bic': k=cubic(p/4)
        elif method=='area': k=(p.abs()<2).float()
        elif method=='linear': k=(p.abs()<1).float()
        k/=k.sum()
        resize=k[:,None]*k
        return F.conv2d(resize[None,None],g[None,None],padding=24)[0,0]
    def apply_candidate(y,k):
        pad=(k.shape[0]-4)//2
        return F.conv2d(F.pad(y[None,None],(pad,)*4,mode='reflect'),k[None,None],stride=4)[0,0]
    t=np.array([profile(mono(a)) for a in R.targets()])
    hrs=[mono(a) for a in R.fit_hr(30)]
    # same-size generic crops; spectra from 2 orientations to neutralize scene bias
    hrs=[a[:1024,:1536] if i%2==0 else a[:1024,:1536].T.contiguous() for i,a in enumerate(hrs)]
    def residual(p):
        dif=(p-p[:,:1]).mean(0)-(t-t[:,:1]).mean(0)
        valid=np.array([bool(m.any()) for m in bands]).reshape(-1,12)
        return np.sqrt(np.mean(dif[4:][valid[4:]]**2)),dif
    candidates=[('bic',2.05,.55,75),('bic',2.,.8,78),('bic',2.15,.8,78),('bic',1.85,.6,78),('area',2.1,.65,75),('area',1.85,.45,75),('linear',2.5,1.35,75),('linear',2.7,1.6,75),('linear',2.5,1.55,78)]
    for method,ma,mi,angl in candidates:
        k=make_kernel(method,ma,mi,angl)
        profiles=np.array([profile(apply_candidate(a,k)) for a in hrs])
        err,res=residual(profiles)
        print(method,ma,mi,angl,round(err,3),'at .30,.44',np.round(res[[3,5],::2],2),'corner',np.round(res[8,[3,9]],2),flush=True)


    R.compare(degrade,n=30)

def full_check():

    sample = np.full((8, 16, 3), 97, dtype=np.uint8)
    reduced = degrade(sample)
    assert reduced.shape == (2, 4, 3) and reduced.dtype == np.uint8
    assert (reduced == 97).all()
    original=R.load().to(memory_format=torch.channels_last)
    net=R.load().to(memory_format=torch.channels_last)
    sd=torch.load("submission/edited.pt",map_location="cpu",weights_only=True)
    net.load_state_dict(sd,strict=True)
    assert all(torch.isfinite(v).all() for v in net.state_dict().values())
    print('verified',len(sd),'tensors',sum(v.numel() for v in sd.values()),'elements')
    del sd
    def predict(m,l):
        return m(R.to_t(l)[None].contiguous(memory_format=torch.channels_last))[0]
    def rmse_y(a,b):
        w=torch.tensor([.299,.587,.114],device='cuda').view(3,1,1)
        return (((a-b)*w).sum(0)[4:-4,4:-4].square().mean().sqrt()*255).item()
    def grads(im):
        y=(.299*im[0]+.587*im[1]+.114*im[2])[8:-8,8:-8]
        return np.array([float(torch.diff(y,dim=j).abs().mean()*255) for j in (-1,-2)])
    scores=[]
    for i,h in enumerate(R.fit_hr()[38:],38):
        h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        hr=R.to_t(h)
        row=[]
        for l in [degrade(h),R.bicubic(h)]:
            row.extend([R.psnr_y(predict(m,l),hr) for m in [original,net]])
        scores.append(row)
        print('held',i,np.round(row,3),flush=True)
    s=np.array(scores);delta=s[:,1::2]-s[:,::2]
    print('held means',s.mean(0),'gains',delta.mean(0),'reserve gains',delta[-4:].mean(0))
    rows=[]
    for i,l in enumerate(R.targets()):
        row=[]
        for m in (original,net):
            sr=predict(m,l).clamp(0,1)
            recon=R.to_t(degrade(R.to_img(sr)))
            row.extend([rmse_y(recon,R.to_t(l)),*grads(sr)])
        rows.append(row)
        print('real',i,'consistencyRMSE/gx/gy',np.round(row,3),flush=True)
    print('real means',np.mean(rows,0))


def full_validation(net, data):
    result=[]
    for hr,source,ordinary in data:
        row=[]
        for x in [source,ordinary]:
            inp=x[None].contiguous(memory_format=torch.channels_last)
            row.append(R.psnr_y(net(inp)[0],hr))
        result.append(row)
    return np.array(result)


def select_weights(net,earlier,later):
    data=[]
    for h in R.fit_hr()[38:46]:
        h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        data.append([R.to_t(v) for v in (h,degrade(h),R.bicubic(h))])
    parent=R.load().to(memory_format=torch.channels_last)
    base=full_validation(parent,data)
    del parent
    best_score=-float("inf")
    best_alpha=0.
    for alpha in (0.,.5,1.):
        state={key:torch.lerp(earlier[key],later[key],alpha) for key in earlier}
        net.load_state_dict(state)
        gains=full_validation(net,data)-base
        avg=gains.mean(0)
        print('blend',alpha,'full gains',gains.round(3).tolist(),'mean',avg,flush=True)
        # Keep an ordinary-domain margin and inspect the worst individual image.
        if avg[1]>=-.70 and gains[:,1].min()>=-1.6 and avg[0]>best_score+.01:
            best_score,best_alpha=avg[0],alpha
    state={key:torch.lerp(earlier[key],later[key],best_alpha) for key in earlier}
    net.load_state_dict(state)
    print("selected final stage fraction",best_alpha,flush=True)
    R.save(net,"submission/edited.pt")





def run():
    torch.manual_seed(176)
    Path("submission").mkdir(exist_ok=True)
    Path("work").mkdir(exist_ok=True)
    net = R.load().to(memory_format=torch.channels_last)
    data = prepare()
    suite = validation_data()
    base = evaluate(net, suite)

    def report(stage):
        gains = evaluate(net, suite) - base
        print(stage, "crop gains", gains.round(3).tolist(), "mean", gains.mean(0), flush=True)

    fresh = not Path("submission/edited.pt").exists()
    first_checkpoint = "submission/edited.pt" if fresh else None
    train_stage(net, data, seed=176, steps=450, rate=8e-5, checkpoint=first_checkpoint)
    if fresh:
        R.save(net, "submission/edited.pt")
    report("warm-up")
    train_stage(net, data, seed=904, steps=2800, rate=1.1e-4, ordinary=4, balanced=True)
    if fresh:
        R.save(net, "submission/edited.pt")
    report("balanced")
    polish(net, data, suite)
    if fresh:
        R.save(net, "submission/edited.pt")
    report("domain supervision")
    earlier = {name: value.detach().clone() for name, value in net.state_dict().items()}
    specialize(net, data)
    report("source-rich")
    later = {name: value.detach().clone() for name, value in net.state_dict().items()}
    select_weights(net, earlier, later)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose", action="store_true", help="Compare the forward models with source spectra")
    parser.add_argument("--check-only", action="store_true", help="Evaluate the submitted weights without retraining")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.diagnose:
        identify()
    elif args.check_only:
        full_check()
    else:
        identify()
        run()
        torch.cuda.empty_cache()
        full_check()


