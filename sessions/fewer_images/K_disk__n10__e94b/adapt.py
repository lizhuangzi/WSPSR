"""Adapt the supplied RRDB network. Run consecutive stages from the case root."""
import math
import cv2
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import KERNEL, degrade

OUT = Path("submission/edited.pt")
MARK = Path("work/aperture_stage.txt")
N_FIT = 38
# (steps, LR patch side, batch, plain bicubic examples per batch, maximum Adam LR)
STAGES = [(1400, 40, 12, 4, 0.00012),
          (1850, 48, 12, 4, 0.000085),
          (1550, 64, 12, 3, 0.000060),
          (1550, 72, 10, 2, 0.000050),
          (760, 72, 10, 2, 0.000025)]

def data(stage):
    hr = [np.ascontiguousarray(a[:a.shape[0]//8*8, :a.shape[1]//8*8])
          for a in R.fit_hr(N_FIT)]
    if stage:
        rng = np.random.RandomState(631 + stage)
        for a in hr.copy():
            scale = rng.uniform(.76, 1.10)
            h, w = (int(s*scale)//8*8 for s in a.shape[:2])
            aug = cv2.resize(a, (w,h), interpolation=cv2.INTER_LANCZOS4)
            # Vary the appearance of the HR scene identically on both domains.
            gamma = rng.uniform(.75, 1.37)
            lut = np.rint(255*(np.arange(256)/255)**gamma).astype(np.uint8)
            hr.append(lut[aug])
    def byte(a):
        return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).cuda()
    return [(byte(a), byte(degrade(a)), byte(R.bicubic(a))) for a in hr]

def error_weights(net, pairs, side):
    # A full-image PSNR averages squared errors before taking the logarithm.
    # Estimate each training image's MSE to approximate that objective.
    rng = np.random.RandomState(3192)
    weights = torch.empty((len(pairs),2),device="cuda")
    luma = torch.tensor([.299,.587,.114],device="cuda").view(1,3,1,1)
    for i,(h,s,b) in enumerate(pairs):
        for domain,a in enumerate((s,b)):
            xs,ys = [],[]
            for _ in range(6):
                y = rng.randint(a.shape[1]-side+1)
                x = rng.randint(a.shape[2]-side+1)
                xs.append(a[:,y:y+side,x:x+side])
                ys.append(h[:,4*y:4*(y+side),4*x:4*(x+side)])
            low = torch.stack(xs).contiguous(memory_format=torch.channels_last).float()/255
            high = torch.stack(ys).float()/255
            d = ((net(low)-high)*luma).sum(1)[:,8:-8,8:-8]
            weights[i,domain] = (.0125/(d.square().mean()+.00005)).clamp(3,80)
    return weights

def training_batch(pairs, side, batch, clean, rng):
    inputs, targets, indices = [], [], []
    for j in range(batch):
        index = rng.randint(len(pairs))
        indices.append(index)
        h, s, b = pairs[index]
        a = b if j < clean else s
        y = rng.randint(a.shape[1] - side + 1)
        x = rng.randint(a.shape[2] - side + 1)
        inputs.append(a[:, y:y+side, x:x+side])
        targets.append(h[:, 4*y:4*(y+side), 4*x:4*(x+side)])
    X, Y = torch.stack(inputs), torch.stack(targets)
    if rng.randint(2):
        X, Y = X.flip((2,)), Y.flip((2,))
    if rng.randint(2):
        X, Y = X.flip((3,)), Y.flip((3,))
    if rng.randint(2):
        X, Y = X.transpose(2, 3), Y.transpose(2, 3)
    X,Y = [t.contiguous(memory_format=torch.channels_last).float().div_(255) for t in (X,Y)]
    return X,Y,indices

def run_stage(stage):
    steps, side, batch, clean, rate = STAGES[stage]
    torch.manual_seed(371 + stage)
    rng = np.random.RandomState(371 + stage)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    net = R.load().to(memory_format=torch.channels_last)
    if stage:
        shutil.copyfile(OUT, "work/prior.pt")
        net.load_state_dict(torch.load(OUT, map_location="cpu", weights_only=True))
    pairs = data(stage)
    if stage >= 4:
        image_weights = error_weights(net,pairs,side)
    if stage:
        teacher = R.load().to(memory_format=torch.channels_last)
        head = torch.nn.Conv2d(64, 1, 1, device="cuda")
        features = []
        def capture(_module, _args, output):
            features.append(output)
        hook = net.model[1].register_forward_hook(capture)
    if stage >= 3:
        observed = [R.to_t(a) for a in R.targets()[:8]]
        kernel = torch.as_tensor(KERNEL, device="cuda", dtype=torch.float32)[None,None]
    net.requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=rate, fused=(stage == 0), foreach=(stage > 0))
    if stage:
        opt.add_param_group({"params": head.parameters(), "lr": rate*5})
    # Shadow weights average the last few dozen updates, slowing down early in each restart.
    shadow = [p.detach().clone() for p in net.parameters()]
    params = list(net.parameters())
    luma = torch.tensor([.299,.587,.114],device="cuda").view(1,3,1,1)
    for step in range(steps):
        lr = rate * min(1.,(step+1)/45) * (.10+.90*.5*(1+math.cos(math.pi*step/steps)))
        opt.param_groups[0]["lr"] = lr
        X, Y, indices = training_batch(pairs, side, batch, clean, rng)
        use_real = stage >= 3 and step % 4 == 0
        if use_real:
            crops = []
            for _ in range(2):
                a = observed[rng.randint(len(observed))]
                y = rng.randint(a.shape[1] - side + 1)
                x = rng.randint(a.shape[2] - side + 1)
                crops.append(a[:,y:y+side,x:x+side])
            real = torch.stack(crops).contiguous(memory_format=torch.channels_last)
            X = torch.cat((X,real))
        if stage:
            opt.param_groups[1]["lr"] = lr*5
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(stage < 4)):
                clean_teacher = teacher(X[:clean]).float()[:,:,8:-8,8:-8]
            features.clear()
        with torch.enable_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=(stage < 4)):
            pred = net(X).float()
            # Ignore the artificial zero-padding boundary of a training crop.
            diff = (pred[:batch]-Y)[:,:,8:-8,8:-8]
            yd = (diff*luma).sum(1)
            rgb = diff.abs().mean((1,2,3))
            rms = (yd.square().mean((1,2)) + (2/255)**2).sqrt()
            loss = (.50*rgb+.50*rms).mean()
            if stage >= 2:
                weight = (.025 / rms.detach()).sqrt().clamp(.60, 1.65)
                loss = (weight*(.32*rgb+.68*rms)).mean()
            if stage >= 4:
                domains = (torch.arange(batch,device="cuda") < clean).long()
                importance = image_weights[indices,domains]
                aligned = importance*yd.square().mean((1,2))
                loss = (.25*rgb+.25*rms+.50*aligned).mean()
            if stage:
                # Penalize clean patches on which the edit is worse than the original.
                # Scaling by teacher error gives smooth images a meaningful vote.
                ref = ((clean_teacher-Y[:clean,:,8:-8,8:-8])*luma).sum(1)
                ref_rms = (ref.square().mean((1,2))+(2/255)**2).sqrt()
                excess = (rms[:clean] - 1.025*ref_rms).clamp_min(0)
                loss = loss + .50*(excess*(.025/ref_rms).sqrt().clamp(.5,2.)).mean()
                # A disposable 1x1 readout teaches the trunk the known domain label.
                logits = head(features.pop())[:,0,4:-4,4:-4].float()
                labels = torch.ones_like(logits)
                labels[:clean] = 0.
                loss = loss + .0025*F.binary_cross_entropy_with_logits(logits, labels)
        if use_real:
            with torch.enable_grad():
                sr = pred[batch:].clamp(0,1).reshape(-1,1,4*side,4*side)
                low = F.conv2d(F.pad(sr,(6,6,6,6),mode="reflect"),kernel,stride=4)
                residual = (low.reshape_as(real)-real)[:,:,5:-5,5:-5]
                # Any pre-rounding value in the observed half-code interval is consistent.
                loss = loss + .30*(residual.abs()-.5/255).clamp_min(0).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, .6)
        opt.step()
        if (step+1)%4 == 0:
            torch._foreach_lerp_(shadow, [p.detach() for p in params], max(.045,4/(step+1)))
        if (step+1)%350==0 or step+1==steps:
            print("stage",stage+1,"step",step+1,"loss",float(loss),flush=True)
            if step+1<steps:
                R.save(net, "work/partial.pt")
    opt.zero_grad(set_to_none=True)
    if stage:
        hook.remove()
    for p,v in zip(params,shadow):
        p.copy_(v)
    R.save(net,str(OUT))
    partial=Path("work/partial.pt")
    partial.unlink(missing_ok=True)
    MARK.write_text(str(stage+1))
    print("saved stage",stage+1,flush=True)

if __name__=="__main__":
    stage=int(MARK.read_text()) if MARK.exists() else 0
    if stage < len(STAGES):
        run_stage(stage)
    else:
        print("All stages have been saved.")
