"""Adapt the original x4 state dict to the source. Run on the case GPU."""
import os
import shutil
import time

import numpy as np
import torch

import resolve as R
from degrade import degrade, _project

DESTINATION = "submission/edited.pt"
CHANNELS_LAST = torch.channels_last
FIRST_STAGE = "work/area_stage1.pt"


def crop8(image):
    h, w = image.shape[:2]
    return np.ascontiguousarray(image[:h // 8 * 8, :w // 8 * 8])


def orient(image, code):
    if code & 1:
        image = image.swapaxes(0, 1)
    if code & 2:
        image = image[::-1]
    if code & 4:
        image = image[:, ::-1]
    return np.ascontiguousarray(image)


def to_byte_tensor(image):
    return torch.as_tensor(np.ascontiguousarray(image), device="cuda").permute(2, 0, 1)


def make_bank(images, orientations):
    bank = []
    for image in images:
        clean = R.bicubic(image)
        for code in orientations:
            hr = orient(image, code)
            bank.append((to_byte_tensor(hr), to_byte_tensor(orient(clean, code)),
                         to_byte_tensor(degrade(hr))))
    return bank


def patches(bank, rng, side, clean_count, count):
    inputs, targets = [], []
    for index in range(count):
        hr, clean, source = bank[rng.randint(len(bank))]
        lr = clean if index < clean_count else source
        y = rng.randint(lr.shape[1] - side + 1)
        x = rng.randint(lr.shape[2] - side + 1)
        inputs.append(lr[:, y:y+side, x:x+side])
        targets.append(hr[:, 4*y:4*(y+side), 4*x:4*(x+side)])
    return tuple(torch.stack(items).contiguous(memory_format=CHANNELS_LAST).float().div_(255)
                 for items in (inputs, targets))


def crop_scores(net, pairs):
    per_image = []
    for hr, lr in pairs:
        h, w = lr.shape[:2]
        height, width = min(h, 96), min(w, 96)
        errors = []
        for fy, fx in ((.20, .30), (.65, .80), (.45, .10), (.80, .45)):
            y, x = int((h-height)*fy), int((w-width)*fx)
            patch = R.to_t(lr[y:y+height, x:x+width])[None].contiguous(memory_format=CHANNELS_LAST)
            sr = net(patch)[0, :, 24:-24, 24:-24]
            ref = R.to_t(hr[4*y+24:4*(y+height)-24, 4*x+24:4*(x+width)-24])
            errors.append(10**(-R.psnr_y(sr, ref)/10))
        per_image.append(-10*np.log10(np.mean(errors)))
    return np.array(per_image)


def train(stage, net, teacher, bank, validation, reference, steps, rate, side, clean_count, checkpoints):
    rng = np.random.RandomState(491 + stage)
    parameters = list(net.parameters())
    for parameter in parameters:
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(parameters, lr=rate, fused=True)
    luma = torch.tensor([.299, .587, .114], device="cuda")[None, :, None, None]
    real = [to_byte_tensor(a) for a in R.targets()[:15]] if stage == 2 else []
    start = time.monotonic()
    best = (crop_scores(net, validation[0])-reference[0]).mean()
    for step in range(1, steps+1):
        cosine = .5 * (1 + np.cos(np.pi*(step-1)/steps))
        optimizer.param_groups[0]["lr"] = rate * (.07 + .93*cosine)
        lr, hr = patches(bank, rng, side, clean_count, 12)
        if real:
            observed = []
            for _ in range(2):
                image = real[rng.randint(len(real))]
                y = rng.randint(image.shape[1] - side + 1)
                x = rng.randint(image.shape[2] - side + 1)
                observed.append(image[:, y:y+side, x:x+side])
            observed = torch.stack(observed).float().div_(255)
            lr = torch.cat((lr, observed)).contiguous(memory_format=CHANNELS_LAST)
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            anchor = teacher(lr[:clean_count]).float()[:, :, 12:-12, 12:-12]
        with torch.enable_grad(), torch.autocast("cuda", torch.float16):
            prediction = net(lr).float()
            sr = prediction[:len(hr), :, 12:-12, 12:-12]
            residual = sr - hr[:, :, 12:-12, 12:-12]
            y_error = (residual*luma).sum(1)
            patch_rmse = (y_error.square().mean((1, 2)) + 1e-5).sqrt()
            loss = .48*residual.abs().mean() + .52*patch_rmse.mean()
            loss = loss + .12*(sr[:clean_count] - anchor).abs().mean()
            if real:
                # Allow the half-code interval associated with the final rounding.
                with torch.autocast("cuda", enabled=False):
                    projected = _project(prediction[len(hr):].clamp(0, 1))
                    error = (projected - observed)[:, :, 4:-4, 4:-4]
                    loss = loss + .065 * (error.abs() - .5/255).clamp_min(0).mean()
            scaled = loss*128
        optimizer.zero_grad(set_to_none=True)
        scaled.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 128)
        if torch.isfinite(norm):
            torch._foreach_mul_([p.grad for p in parameters], 1/128)
            optimizer.step()
        if step % 400 == 0:
            print("step", step, "loss", round(loss.item(), 5),
                  "seconds", round(time.monotonic()-start, 1), flush=True)
        if step in checkpoints:
            deltas = np.array([crop_scores(net, p) for p in validation])-reference
            print("validation", stage, step, "mean", deltas.mean(1).round(3),
                  "individual", deltas.round(3).tolist(), flush=True)
            if (deltas[0].mean() > best and deltas[1].mean() > -.70
                    and np.percentile(deltas[1], 20) > -1.15):
                R.save(net, DESTINATION)
                best = deltas[0].mean()
                print("saved", stage, step, flush=True)
    for parameter in parameters:
        parameter.requires_grad_(False)


def run(stage=1):
    torch.manual_seed(491)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs("submission", exist_ok=True)
    images = [crop8(a) for a in R.fit_hr()]
    validation = [[(h, fn(h)) for h in images[38:]] for fn in (degrade, R.bicubic)]
    teacher = R.load().to(memory_format=CHANNELS_LAST)
    student = R.load().to(memory_format=CHANNELS_LAST)
    if stage == 2:
        student.load_state_dict(torch.load(FIRST_STAGE, map_location="cpu", weights_only=True))
    R.save(student, DESTINATION)
    reference = np.array([crop_scores(teacher, pairs) for pairs in validation])
    print("original", reference.round(3).tolist(), flush=True)
    bank = make_bank(images[:38], range(8))
    if stage == 1:
        train(stage, student, teacher, bank, validation, reference,
              steps=4400, rate=1.e-4, side=40, clean_count=3,
              checkpoints=(120, 800, 2000, 3200, 4400))
        shutil.copyfile(DESTINATION, FIRST_STAGE)
    else:
        train(stage, student, teacher, bank, validation, reference,
              steps=3200, rate=3.8e-5, side=52, clean_count=2,
              checkpoints=(600, 1600, 2400, 3200))



def tiled(net,img):
    x=R.to_t(img)
    h,w=x.shape[-2:]
    out=x.new_empty((3,h*4,w*4))
    for y in range(0,h,144):
        for z in range(0,w,144):
            y1,z1=min(y+144,h),min(z+144,w)
            a,b=max(y-24,0),max(z-24,0)
            patch=x[None,:,a:y1+24,b:z1+24].contiguous(memory_format=torch.channels_last)
            pred=net(patch)[0]
            out[:,4*y:4*y1,4*z:4*z1]=pred[:,4*(y-a):4*(y1-a),4*(z-b):4*(z1-b)]
    return out

def final_checks():
    torch.backends.cudnn.allow_tf32=True
    base=R.load().to(memory_format=torch.channels_last)
    edit=R.load().to(memory_format=torch.channels_last)
    result=edit.load_state_dict(torch.load("submission/edited.pt",map_location="cpu",weights_only=True),strict=True)
    print("state",result,flush=True)
    val=R.fit_hr()[38:]
    for kind,fn in (("modeled",degrade),("clean",R.bicubic)):
        scores=[]
        for h in val:
            h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
            l=fn(h)
            gt=R.to_t(h)
            scores.append([R.psnr_y(tiled(net,l),gt) for net in (base,edit)])
        a=np.array(scores)
        print(kind,"mean",a.mean(0),"paired delta",np.round(a[:,1]-a[:,0],3),flush=True)
    rows=[]
    for img in R.targets():
        row=[]
        inp=R.to_t(img)
        for net in (base,edit):
            raw=tiled(net,img)
            sim=R.to_t(degrade(R.to_img(raw)))
            weights=inp.new_tensor([.299,.587,.114])[:,None,None]
            d=((sim-inp)*weights).sum(0)[4:-4,4:-4]*255
            luma=(raw.clamp(0,1)*weights).sum(0)
            gy=(luma[1:]-luma[:-1]).abs().mean()*255
            gx=(luma[:,1:]-luma[:,:-1]).abs().mean()*255
            row.append([d.square().mean().sqrt().item(),d.mean().item(),gx.item(),gy.item()])
        rows.append(row)
    a=np.array(rows)
    print("target mean [LR luma rmse, bias, SR dx, SR dy]",a.mean(0),flush=True)
    print("target RMSE pairs",np.round(a[:,:,0],3).tolist(),flush=True)

if __name__ == "__main__":
    if os.path.isfile(FIRST_STAGE):
        run(2)
        final_checks()
    else:
        run(1)
        R.compare(degrade)
        print("Stage one complete. Run this program again for stage two.", flush=True)
