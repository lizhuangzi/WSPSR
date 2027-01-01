import os
import cv2, numpy as np, torch
import resolve as R
import adapt
from audit import infer
from degrade import degrade

adapt.setup()
net=R.load().to(memory_format=torch.channels_last)
net.load_state_dict(torch.load(adapt.OUT,weights_only=True,map_location="cpu"))
teacher=R.load().to(memory_format=torch.channels_last)
scores=[]
agreement=[]
for i,h in enumerate(R.fit_hr()[40:]):
    # A different ordinary-input view of each reserved scene.
    h=cv2.resize(np.rot90(h).copy(),None,fx=.76,fy=.76,interpolation=cv2.INTER_AREA)
    h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
    if i%2==0:
        h=cv2.cvtColor(cv2.cvtColor(h,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
    b=R.bicubic(h)
    scores.append([R.psnr_y(infer(n,b),R.to_t(h)) for n in (teacher,net)])
    # Independent reference for the complete degradation starting from R.bicubic.
    grid=np.ascontiguousarray(b[::max(1,b.shape[0]//5),::max(1,b.shape[1]//5)])
    rng=np.random.default_rng(np.random.SeedSequence([3109,*grid.reshape(-1).tolist()]))
    noisy=np.rint(b.astype(np.float32)+7*rng.standard_normal(b.shape,dtype=np.float32)).clip(0,255).astype(np.uint8)
    jpeg=cv2.imencode('.jpg',noisy[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,61])[1]
    ref=cv2.imdecode(jpeg,1)[...,::-1]
    diff=np.abs(ref.astype(np.int16)-degrade(h).astype(np.int16))
    agreement.append([np.mean(diff==0),diff.mean(),diff.max()])
scores=np.array(scores)
print('rotated & resized bicubic: means / per-image deltas',scores.mean(0),np.round(scores[:,1]-scores[:,0],3))
print('R.bicubic independently generated pipeline: identical fraction / mean error / max error',np.array(agreement))
