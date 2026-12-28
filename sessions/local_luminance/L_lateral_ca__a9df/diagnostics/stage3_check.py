import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

np.set_printoptions(precision=3, suppress=True, linewidth=180)


def predict(net, low):
    with torch.autocast('cuda', dtype=torch.float16):
        return net(R.to_t(low)[None].contiguous(memory_format=torch.channels_last))[0].float()


def validate(real=True, full_precision=False):
    nets = [R.load().to(memory_format=torch.channels_last) for _ in range(2)]
    state = torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    nets[1].load_state_dict(state,strict=True)
    del state
    def infer(net, low):
        if full_precision: return net(R.to_t(low)[None].contiguous(memory_format=torch.channels_last))[0]
        return predict(net, low)
    scores = []
    for i, hr in enumerate(R.fit_hr()[40:]):
        hr=np.ascontiguousarray(hr[:hr.shape[0]//8*8, :hr.shape[1]//8*8])
        t=R.to_t(hr)
        row = [R.psnr_y(infer(net,lr),t) for lr in [degrade(hr),R.bicubic(hr)] for net in nets]
        scores.append(row)
        print('held',40+i,np.round(row,3),flush=True)
    print('means',np.mean(scores,axis=0),'delta mean',np.mean(scores,axis=0)[1::2]-np.mean(scores,axis=0)[::2])
    print('gains',np.array(scores)[:,1::2]-np.array(scores)[:,::2])
    if real:
        measures=[]
        for lr in R.targets():
            row=[]
            raw=R.to_t(lr)
            for net in nets:
                out=infer(net,lr).clamp(0,1)
                roundtrip=R.to_t(degrade(R.to_img(out)))
                diff=(roundtrip-raw)[:,6:-6,6:-6]*255
                row.extend([float(diff.square().mean().sqrt()),float(diff.abs().mean()),float(diff.mean())])
                low=F.interpolate(out[None],scale_factor=.25,mode='bicubic',align_corners=False,antialias=True)
                hp=(low-F.avg_pool2d(F.pad(low,(1,1,1,1),'reflect'),3,1))[0]
                row.extend([float(F.cosine_similarity(hp[1].flatten(),hp[c].flatten(),dim=0)) for c in [0,2]])
            measures.append(row)
        print('real mean: cycle rmse, mae, signed, rg, bg per net',np.mean(measures,0))
        print('real median',np.median(measures,0))
        print('real RMSE improved',int((np.array(measures)[:,0]>np.array(measures)[:,5]).sum()),'of',len(measures))

if __name__=='__main__':
    validate()

import degrade as sensor_module
saved_sigma=sensor_module.BLUR_SIGMA
nets=[R.load().to(memory_format=torch.channels_last) for _ in range(2)]
nets[1].load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
held=R.fit_hr()[40:]
for sigma in [.43,.60]:
    sensor_module.BLUR_SIGMA=sigma
    scores=[]
    for hr in held:
        hr=np.ascontiguousarray(hr[:hr.shape[0]//8*8, :hr.shape[1]//8*8])
        lr=degrade(hr)
        scores.append([R.psnr_y(predict(net,lr),R.to_t(hr)) for net in nets])
    m=np.mean(scores,0)
    print('blur stress',sigma,'base/edited',np.round(m,3),'gain',round(m[1]-m[0],3))
sensor_module.BLUR_SIGMA=saved_sigma

"""Test a small, regularized luminance readout correction on frozen features."""
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from adapt import OUTPUT, prepare
from degrade import degrade


def fit_direction(net, teacher):
    rng = np.random.RandomState(1212)
    images, _ = prepare(teacher, translations=0, seed=1200)
    layer = net.model[10]
    features = {}
    hook = layer.register_forward_pre_hook(lambda module, args: features.update(x=args[0]))
    g, rhs = R._new(layer.in_channels, 1)
    lum = torch.tensor([.299, .587, .114], device='cuda')[:, None, None]
    for hr, sources, ordinary, anchor in images:
        for j in range(12):
            clean = j < 4
            lr = ordinary if clean else sources[0][0]
            y, x = rng.randint(lr.shape[1]-48+1), rng.randint(lr.shape[2]-48+1)
            roi = (slice(None),slice(4*y,4*(y+48)),slice(4*x,4*(x+48)))
            high = hr[roi].float()/255
            target = torch.lerp(high, anchor[roi].float()/255, .88) if clean else high
            with torch.autocast('cuda',dtype=torch.float16):
                pred = net(lr[:,y:y+48,x:x+48][None].float().contiguous(memory_format=torch.channels_last)/255)[0].float()
            residual = ((target-pred.clamp(0,1))*lum).sum(0)
            actual_err = ((high-pred.clamp(0,1))*lum).sum(0)
            importance = 1/(actual_err[16:-16,16:-16].square().mean()+.00006)
            # The derivative of clipped luminance for a unit common RGB shift.
            deriv = (((pred>0)&(pred<1))*lum).sum(0)
            ys = rng.randint(16, 192-16, 2048)
            xs = rng.randint(16, 192-16, 2048)
            loc = torch.as_tensor(192*ys+xs,device='cuda')
            design = F.unfold(features.pop('x').float(),3,padding=1)[0,:,loc].T
            design = torch.cat((design,torch.ones_like(design[:,:1])),1)
            design = design*deriv.flatten()[loc,None]
            g += ((design.T@design)*importance).double()
            rhs += ((design.T@residual.flatten()[loc,None])*importance).double()
    hook.remove()
    return R._solve(g,rhs,.002).expand(-1,3)


def evaluate(net, tests):
    results=[]
    for hr,model,ordinary in tests:
        row=[]
        for lr in (model,ordinary):
            with torch.autocast('cuda',dtype=torch.float16):
                out=net(R.to_t(lr)[None].contiguous(memory_format=torch.channels_last))[0].float()
            row.append(R.psnr_y(out,hr))
        results.append(row)
    return np.array(results)


def trial():
    net=R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(OUTPUT,map_location='cpu',weights_only=True))
    delta=fit_direction(net,R.load().to(memory_format=torch.channels_last))
    tests=[]
    for h in R.fit_hr()[40:]:
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        tests.append((R.to_t(h),degrade(h),R.bicubic(h)))
    layer=net.model[10]
    original_weight,original_bias=layer.weight.clone(),layer.bias.clone()
    initial=evaluate(net,tests)
    print('uncalibrated',initial.mean(0))
    for gain in [.35,.7]:
        layer.weight.copy_(original_weight)
        layer.bias.copy_(original_bias)
        R._add(layer,delta*gain)
        scores=evaluate(net,tests)
        print('readout gain',gain,'mean',scores.mean(0),'mean delta',(scores-initial).mean(0),
              'per-scene deltas',np.round(scores-initial,3),flush=True)
    # This experiment only evaluates candidates. The selected state dict on disk is untouched.


if __name__=='__main__':
    trial()


for label, imgs in [('observed',R.targets()), ('simulated',[degrade(h) for h in R.fit_hr(25)])]:
    rows=[]
    for im in imgs:
        x=R.to_t(im)[None]*255
        mu=x.mean((-1,-2))
        # Pixels in 5x5 neighborhoods that are entirely near black or white
        dark=F.max_pool2d(x,5,1).amin((-1,-2))
        bright=(-F.max_pool2d(-x,5,1)).amax((-1,-2))
        # Largest possible convex mix with the spatial channel mean, given
        # bounded inputs, including a one-level allowance for quantization.
        limit=torch.minimum((dark+1)/mu.clamp(min=1),(256-bright)/(255-mu).clamp(min=1))
        rows.append([float(dark.min()),float(bright.max()),float(limit.min())])
    print(label,'flat min/max, upper bound on mean veiling fraction',np.round(rows,3))
