"""Run in the GPU case directory. Repeated invocations advance one training stage."""
import os
from pathlib import Path
import time
import math

import numpy as np
import torch
import torch.nn.functional as F
import cv2

import resolve as R
from degrade import source_signal, NOISE_SD


STAGES = [(1000, 0.00016), (2000, 0.000085), (2400, 0.000055), (2800, 0.000065), (2600, 0.00004), (3400, 0.000045)]
CHECKPOINT = Path("work/progress.pt")
SUBMISSION = "submission/edited.pt"
N_TRAIN = 40


def prepare_data(stage):
    data = []
    originals = R.fit_hr(N_TRAIN)
    images = list(originals)
    if stage >= 3:
        # Widen the distribution of scene scales and tonal ranges before making pairs.
        augmentation = np.random.RandomState(900 + stage)
        for original in originals:
            scale = augmentation.uniform(.62, .95)
            scaled = cv2.resize(original, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            a, b = augmentation.randint(0, 4, size=2)
            scaled = scaled[a:, b:]
            gain = augmentation.uniform(.78, 1.14)
            bias = augmentation.uniform(-12, 14)
            gamma = augmentation.uniform(.80, 1.35)
            lut = np.rint(255*gain*(np.arange(256)/255)**gamma + bias).clip(0,255).astype(np.uint8)
            images.append(cv2.LUT(scaled, lut))
            if stage == 5:
                q, r = augmentation.randint(0,4,size=2)
                images.append(np.ascontiguousarray(original[q:,r:]))
    for im in images:
        im = np.ascontiguousarray(im[:im.shape[0]//8*8, :im.shape[1]//8*8])
        tensors = []
        for array in (im, source_signal(im), R.bicubic(im)):
            tensors.append(torch.as_tensor(array, device="cuda").permute(2, 0, 1))
        data.append(tensors)
    return data


def get_batch(data, rng, batch, side, clean_n):
    hr, lr = [], []
    for i in range(batch):
        h, signal, clean = data[rng.randint(len(data))]
        row = rng.randint(0, clean.shape[1]-side+1)
        col = rng.randint(0, clean.shape[2]-side+1)
        pair = (h[:,4*row:4*(row+side),4*col:4*(col+side)],
                (signal if i >= clean_n else clean)[:,row:row+side,col:col+side])
        # Joint rotations and reflections preserve the centred isotropic filter.
        if rng.rand() < 0.5:
            pair = tuple(v.transpose(-1,-2) for v in pair)
        axis = tuple(j for j in (1,2) if rng.rand() < 0.5)
        if axis:
            pair = tuple(torch.flip(v, axis) for v in pair)
        hr.append(pair[0])
        lr.append(pair[1])
    x = torch.stack(lr).float()
    noisy = x[clean_n:]
    noisy.add_(torch.randn_like(noisy), alpha=NOISE_SD).round_().clamp_(0,255)
    return x.div_(255).contiguous(memory_format=torch.channels_last), torch.stack(hr).float().div_(255)


def run():
    os.makedirs("submission", exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(1)
    net = R.load().to(memory_format=torch.channels_last)
    stage = 0
    if CHECKPOINT.exists():
        ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        stage = ck["stage"]
        net.load_state_dict(ck["weights"])
        del ck
    if stage >= len(STAGES):
        print("All stages completed.")
        return stage
    steps, peak_lr = STAGES[stage]
    seed = 2180 + stage
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    data = prepare_data(stage)
    teacher = R.load().to(memory_format=torch.channels_last) if stage >= 3 else None
    side = [40, 40, 40, 48, 56, 56][stage]
    clean_n = 3 if stage >= 3 else 4
    net.requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=peak_lr, fused=True)
    luma = torch.tensor([.299,.587,.114],device="cuda").view(1,3,1,1)
    mean_weights = [p.detach().clone() for p in net.parameters()]
    t0 = time.monotonic()
    with torch.enable_grad():
        for step in range(1,steps+1):
            rate = peak_lr * (.11+.89*(1+math.cos(math.pi*(step-1)/steps))*.5)
            opt.param_groups[0]["lr"] = rate
            x, y = get_batch(data, rng, 12, side, clean_n)
            with torch.autocast("cuda",dtype=torch.float16):
                sr = net(x)
            error = (sr.float()-y)[:,:,12:-12,12:-12]
            dy = (error*luma).sum(1,keepdim=True)
            # Per-patch RMSE balances textures and smooth areas, and tracks dB.
            rmse = (dy.square().mean((1,2,3)) + (1/255)**2).sqrt()
            loss = .60 * rmse.mean() + .40 * error.abs().mean()
            if teacher is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    reference = teacher(x[:clean_n])
                drift = (sr[:clean_n].float()-reference.float())[:,:,12:-12,12:-12]
                if stage == 5:
                    # On easy bicubic patches, a sub-count error can cost several dB.
                    # Emphasize teacher agreement relative to its reconstruction error.
                    with torch.no_grad():
                        teacher_err = (reference.float()-y[:clean_n])[:,:,12:-12,12:-12]
                        difficulty = teacher_err.abs().mean((1,2,3))
                        anchor = (.030/(difficulty+.007)).clamp(.60,3.0)
                    loss = loss + .14*(anchor*drift.abs().mean((1,2,3))).mean()
                else:
                    loss = loss + .10 * drift.abs().mean()
            opt.zero_grad(set_to_none=True)
            (loss*128).backward()
            grads = [p.grad for p in net.parameters() if p.grad is not None]
            torch._foreach_mul_(grads,1/128)
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
            if norm.isfinite():
                opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(mean_weights,list(net.parameters()),max(.012, 1/step))
            if step%250 == 0 or step == steps:
                print(f"stage {stage+1} step {step}/{steps} loss {float(loss):.5f} seconds {time.monotonic()-t0:.1f}",flush=True)
                if stage == 0 and step==250:
                    R.save(net,SUBMISSION)
    with torch.no_grad():
        torch._foreach_copy_(list(net.parameters()),mean_weights)
    R.save(net,SUBMISSION)
    torch.save(dict(stage=stage+1,weights={k:v.cpu() for k,v in net.state_dict().items()}),
               CHECKPOINT.with_suffix(".tmp"))
    os.replace(CHECKPOINT.with_suffix(".tmp"),CHECKPOINT)
    print(f"Saved stage {stage+1}",flush=True)
    return stage + 1


def calibrate(net):
    # Collect the input of the final 3x3 convolution; fit a shared RGB increment.
    layer = net.model[10]
    capture = []
    handle = layer.register_forward_pre_hook(lambda module, inputs: capture.append(inputs[0]))
    gram, rhs = R._new(layer.in_channels,1)
    data = prepare_data(0)
    rng = np.random.RandomState(7821)
    torch.manual_seed(7821)
    yweights = torch.tensor([.299,.587,.114],device='cuda').view(1,3,1,1)
    try:
        for step in range(150):
            x, gt = get_batch(data,rng,8,48,3)
            sr = net(x)
            feat = capture.pop()
            error = ((gt-sr)*yweights).sum(1)
            # Sample one HR lattice phase per batch with valid context.
            a,b = 12+rng.randint(4),12+rng.randint(4)
            z = F.unfold(feat[:,:,a-1:-10,b-1:-10],3,stride=4).transpose(1,2)
            er = error[:,a:-11:4,b:-11:4].flatten(1)
            assert er.shape == z.shape[:2]
            z = torch.cat((z,torch.ones_like(z[:,:,:1])),dim=2)
            # Per-patch scale approximates the per-image dB objective. Penalize
            # clean-domain movement via extra zero-residual observations.
            inv = (error[:,12:-12,12:-12].square().mean((1,2))+.015**2).rsqrt()
            z = z*inv[:,None,None]
            er = er*inv[:,None]
            zz = z.reshape(-1,z.shape[-1])
            gram += (zz.T@zz).double()
            clean = z[:3].reshape(-1,z.shape[-1])
            gram += .65*(clean.T@clean).double()
            rhs += (zz.T @ er.reshape(-1,1)).double()
    finally:
        handle.remove()
    solution = R._solve(gram,rhs,.0025)
    print('calibration update RMS',float(solution.square().mean().sqrt()),flush=True)
    R._add(layer, solution.expand(-1, 3).contiguous())


if __name__ == "__main__":
    completed = run()
    if completed == len(STAGES):
        # Rebuild from the uncalibrated average, so the final write can be retried.
        net = R.load().to(memory_format=torch.channels_last)
        trained = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        net.load_state_dict(trained["weights"], strict=True)
        del trained
        calibrate(net)
        R.save(net, SUBMISSION)
        print("Saved final calibrated weights.", flush=True)