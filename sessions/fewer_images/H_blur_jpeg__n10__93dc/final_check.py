"""Re-evaluate the chosen weights, reusing original scores printed by verify.py."""
import numpy as np
import cv2
import torch
from pathlib import Path
import verify as V
import resolve as R
from degrade import degrade

base_db=np.array([[27.750,30.498],[26.193,30.032],[25.968,30.079],[27.682,31.603],
                  [36.355,43.977],[35.699,48.073],[21.947,27.028],[23.066,27.925],
                  [24.989,30.043],[25.038,29.027],[19.987,24.194],[26.526,31.109]])
scores=[];box=[];model=[];real=[]
for i,h in enumerate(R.fit_hr()[38:]):
    h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
    j,b=degrade(h),R.bicubic(h)
    if i==0:
        probe=j[:176,:192]
        direct=V.edit(R.to_t(probe)[None].contiguous(memory_format=torch.channels_last))[0]
        e=(direct-V.infer(V.edit,probe)).abs()*255
        print("tile err",float(e.mean()),float(e.max()))
    row=[]
    for a in (j,b):
        u=V.infer(V.edit,a)
        row.append(R.psnr_y(u,R.to_t(h)))
        if a is j:model.append(V.consistency(a,R.bicubic(R.to_img(u))))
    scores.append(row)
    area=cv2.resize(h,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
    z=cv2.imdecode(cv2.imencode('.jpg',area[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,41])[1],1)[:,:,::-1].copy()
    y,x=(z.shape[0]-112)//2,(z.shape[1]-112)//2
    box.append(R.psnr_y(V.infer(V.edit,z[y:y+112,x:x+112]),R.to_t(h[4*y:4*(y+112),4*x:4*(x+112)]),border=24))
for a in R.targets():
    u=V.infer(V.edit,a)
    real.append(V.consistency(a,R.bicubic(R.to_img(u))))
d=scores-base_db
print("per-image delta, means, min, max",d,d.mean(0),d.min(0),d.max(0))
print("absolute mean",np.mean(scores,0),"box",np.mean(box))
print("model consistency",np.mean(model,0),"real consistency",np.mean(real,0),"real ratios",np.array(real)[:,0])
print("final state",sum(p.numel() for p in V.edit.parameters()),Path('work/rank.json').read_text(),flush=True)
import ordinary_check
for name in ("work/last.pt","work/anchor.pt","work/continue_stage.py","montage.jpg"):
    Path(name).unlink(missing_ok=True)
print("submission bytes",Path("submission/edited.pt").stat().st_size,flush=True)

