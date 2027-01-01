"""Full-frame evaluation, independent of the training loop and its crop sampler."""
import numpy as np
import torch
import resolve as R
from degrade import degrade, _project

np.set_printoptions(precision=3, linewidth=160, suppress=True)
torch.set_grad_enabled(False)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
hrs = R.fit_hr()[38:]
sources = [np.ascontiguousarray(h[:h.shape[0]//8*8, :h.shape[1]//8*8]) for h in hrs]
bic = [R.bicubic(h) for h in hrs]
sim = [degrade(h) for h in sources]
targets = R.targets()
w = torch.tensor([.299,.587,.114], device='cuda')[:,None,None]
assert np.array_equal(sim[0],degrade(sources[0]))
for h, x in zip(sources,sim):
    assert x.shape == (h.shape[0]//4,h.shape[1]//4,3) and x.dtype == np.uint8

def axis_gap(im):
    x = R.to_t(im).mean(0)
    p = x.unfold(0,48,24).unfold(1,48,24).reshape(-1,48,48)
    win = torch.hann_window(48,device='cuda')
    f = torch.fft.fftfreq(48,device='cuda')
    fy,fx = torch.meshgrid(f,f,indexing='ij')
    r = (fx.square()+fy.square()).sqrt()
    spec = torch.fft.fft2((p-p.mean((-2,-1),keepdim=True))*win*win[:,None]).abs().square()
    levels = []
    for axis in (fx,fy):
        sector = axis.abs() / r.clamp_min(1e-8) > np.cos(np.deg2rad(12))
        lo = spec[:,sector&(r>=.12)&(r<.22)].mean(-1)
        hi = spec[:,sector&(r>=.435)&(r<.5)].mean(-1)
        sel = (p.std((-1,-2))>.025)&(lo>.015)
        levels.append(((hi[sel]+.00001)/(lo[sel]+.00001)).log10().median())
    return float(levels[0]-levels[1])

for label, ims in [('targets',targets),('heldout bicubic',bic),('heldout source model',sim)]:
    vals = np.array([axis_gap(im) for im in ims])
    print(label,'directional spectral gap',vals.round(3),'median',np.nanmedian(vals),'mean',np.nanmean(vals),flush=True)

def render(net, im):
    x = R.to_t(im)[None].contiguous(memory_format=torch.channels_last)
    return net(x)[0]

def response_stress(net):
    results = []
    for h in sources:
        hh, ww = h.shape[0]//4, h.shape[1]//4
        patches = []
        for f in (.24,.52,.78):
            y,x = round((hh-88)*f)*4, round((ww-88)*(1.-f))*4
            patches.append(R.to_t(h[y:y+352,x:x+352]))
        hr = torch.stack(patches)
        response = _project(hr)
        row = []
        for power in (1.,1.10,1.20,1.30):
            lr = (response.pow(power/1.20)*255).round()/255
            with torch.autocast('cuda',dtype=torch.float16):
                sr = net(lr.contiguous(memory_format=torch.channels_last)).float()
            rgb = (sr.clamp(0,1)*255).round()/255 - hr
            y = (rgb*torch.tensor([65.481,128.553,24.966],device='cuda')[None,:,None,None]).sum(1)
            row.append(float(10*torch.log10(255**2/y[:,32:-32,32:-32].square().mean())))
        results.append(row)
    return np.mean(results,0)

def rotated_clean(net):
    per_scene = []
    lum = torch.tensor([65.481,128.553,24.966],device='cuda')[None,:,None,None]
    for hr, lr in zip(hrs,bic):
        h,w = lr.shape[:2]
        small,big = [],[]
        for fy,fx in ((.25,.25),(.5,.5),(.75,.75)):
            y,x = round((h-96)*fy),round((w-96)*fx)
            small.append(R.to_t(lr[y:y+96,x:x+96]))
            big.append(R.to_t(hr[4*y:4*(y+96),4*x:4*(x+96)]))
        small,big = torch.stack(small),torch.stack(big)
        row = []
        for k in range(4):
            inp = torch.rot90(small,k,(-2,-1)).contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda',dtype=torch.float16):
                pred = net(inp).float()
            delta = (pred.clamp(0,1)*255).round()/255 - torch.rot90(big,k,(-2,-1))
            mse = (delta*lum).sum(1)[:,32:-32,32:-32].square().mean()
            row.append(float(10*torch.log10(255**2/mse)))
        per_scene.append(row)
    return np.mean(per_scene,0)

scores = []
cycles = []
for label in ('original','edited'):
    net = R.load().to(memory_format=torch.channels_last)
    if label == 'edited':
        state = torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
        net.load_state_dict(state,strict=True)
        assert all(torch.isfinite(t).all().item() for t in state.values())
        print('strict reload',len(state),'tensors',sum(p.numel() for p in net.parameters()),'parameters',flush=True)
        del state
    db = []
    for h,s,b,d in zip(hrs,sources,bic,sim):
        db.append([R.psnr_y(render(net,b),R.to_t(h)),R.psnr_y(render(net,d),R.to_t(s))])
    cycle = []
    crops = []
    for idx, im in enumerate(targets):
        sr = render(net,im)
        result = R.to_img(sr)
        if idx in (0,2,3,4,8):
            centers = {0:(.43,.54), 2:(.44,.64), 3:(.50,.50), 4:(.52,.52), 8:(.49,.50)}
            fy, fx = centers[idx]
            y,x = int(result.shape[0]*fy)-90,int(result.shape[1]*fx)-90
            crops.append(result[y:y+180,x:x+180])
        down = R.to_t(degrade(result))
        e = ((down-R.to_t(im))*w).sum(0)[4:-4,4:-4]*255
        bright = ((sr.clamp(0,1).mean((1,2))-R.to_t(im).mean((1,2)))*w[:,0,0]).sum()*255
        cycle.append([float(e.square().mean().sqrt()),float(e.mean()),float(bright)])
    import cv2
    if label == 'original':
        original_crops = crops
    else:
        sheet = np.vstack([np.hstack(original_crops),np.hstack(crops)])
        cv2.imwrite('final_crops.png',np.ascontiguousarray(sheet[:,:,::-1]))
    scores.append(np.array(db))
    cycles.append(np.array(cycle))
    print(label,'PSNR clean, source',scores[-1].round(3),'mean',scores[-1].mean(0).round(3),flush=True)
    print(label,'target RMS, signed mean, brightening',cycles[-1].round(3),'mean',cycles[-1].mean(0).round(3),flush=True)
    print(label,'mean crop PSNR at powers 1.00, 1.10, 1.20, 1.30',response_stress(net).round(3),flush=True)
    print(label,'mean clean crop PSNR at four rotations',rotated_clean(net).round(3),flush=True)
    del net
delta = scores[1]-scores[0]
print('full frame per-image change',delta.round(3),'mean',delta.mean(0).round(3),flush=True)




