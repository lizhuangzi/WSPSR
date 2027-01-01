import cv2
import numpy as np
import torch

import resolve as R
from adapt import initialize
from degrade import degrade

np.set_printoptions(precision=3, suppress=True)
torch.set_num_threads(1)
base, edited = initialize(), initialize()
state = torch.load("submission/edited.pt", weights_only=True, map_location="cpu")
edited.load_state_dict(state, strict=True)
analytic = initialize()
analytic.model[0].weight.div_(analytic.model[0].weight.new_tensor([.915,1.,1.09])[None,:,None,None])


def psnrs(hr, lr, extra=False):
    h = R.to_t(hr)
    x = R.to_t(lr)[None].contiguous(memory_format=torch.channels_last)
    scores = []
    for net in ([base, edited, analytic] if extra else [base, edited]):
        with torch.autocast("cuda", dtype=torch.float16):
            pred = net(x)[0].float()
        scores.append(R.psnr_y(pred, h))
    return np.array(scores)


def encode(img, gains, power=1):
    x = np.maximum(img.astype(np.float32)/255, 0)**power
    return np.uint8(np.clip(x*np.asarray(gains), 0, 1)*255 + .5)


def ranges(im, black=True):
    r = im[:, :, 0].astype("float64")
    if not black:
        r = 255 - im[:, :, 1].astype("float64")
    mask = cv2.dilate(r, np.ones((39,39))) <= 2
    # Trimming the outer border also removes wraparound pairs.
    mask[:20] = mask[-20:] = False
    mask[:, :20] = mask[:, -20:] = False
    err = r - cv2.blur(r, (17,17))
    corr = []
    for dy, dx in [(1,0), (0,1), (1,1), (2,0), (0,2)]:
        x, y = err[mask], np.roll(err, (dy, dx), (0,1))[mask]
        corr.append(np.mean(x*y) / np.mean(x*x))
    return mask.sum(), np.round([(r[mask]==0).mean(), (r[mask]>=2).mean(), *corr],4)


hr0 = np.zeros((1344,2040,3), dtype="uint8")
red_target = R.targets()[0]
print("plateau target", ranges(red_target), "model", ranges(degrade(hr0)), flush=True)
output = {}
for i, h in enumerate(R.fit_hr()):
    if i%5 != 4:
        continue
    h = h[:h.shape[0]//8*8,:h.shape[1]//8*8].copy()
    # Keep the center 1024 square if available. Baseline and edit get the same support.
    left = max(0, (h.shape[1]-1024)//16*8)
    top = max(0, (h.shape[0]-1024)//16*8)
    h = h[top:top+1024, left:left+1024].copy()
    bic = R.bicubic(h)
    area = cv2.resize(h.astype(np.float32), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    soft = cv2.GaussianBlur(h.astype(np.float32), (11,11), 1.4)
    soft = cv2.resize(soft, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    gain = [.915, 1., 1.09]
    tests = [
        ("bicubic", h, bic), ("model", h, degrade(h)),
        ("bicubic_wb", h, encode(bic, gain)), ("area_wb", h, encode(area, gain)),
        ("soft_wb", h, encode(soft, gain)), ("half_wb", h, encode(area,[.955,1.,1.045])),
        ("gamma_0.90", h, encode(area,gain,.90)), ("gamma_1.10", h, encode(area,gain,1.10)),
    ]
    coarse = cv2.resize(h, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA)
    smooth = cv2.resize(coarse, (h.shape[1],h.shape[0]), interpolation=cv2.INTER_CUBIC)
    blocks = cv2.resize((coarse//32)*32, (h.shape[1],h.shape[0]), interpolation=cv2.INTER_NEAREST)
    tests += [("smooth_bicubic", smooth, R.bicubic(smooth)), ("posterized_bicubic", blocks, R.bicubic(blocks))]
    for name, truth, lr in tests:
        output.setdefault(name, []).append(psnrs(truth, lr, name in ("bicubic", "model")))
for name, pairs in output.items():
    scores = np.stack(pairs)
    delta = scores[:,1] - scores[:,0]
    print(name, "means", scores.mean(0).round(3), "mean gain", delta.mean().round(3),
          "per image", delta.round(3), flush=True)

