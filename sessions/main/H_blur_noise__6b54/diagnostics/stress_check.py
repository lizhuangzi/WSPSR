from pathlib import Path
import sys
sys.path.insert(0,str(Path('work').resolve()))
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import _observe
from adapt import SPLIT
np.set_printoptions(precision=3, suppress=True)
nets=[R.load().to(memory_format=torch.channels_last) for _ in range(2)]
nets[1].load_state_dict(torch.load("submission/edited.pt",weights_only=True))
gen=torch.Generator(device='cuda').manual_seed(303)
def inputs(hr, sigma):
    x=R.to_t(hr)[None]*255
    u=torch.arange(-8,9,device='cuda').float()
    k=torch.exp(-.5*(u/sigma)**2);k=k/k.sum()
    x=F.conv2d(F.pad(x,(8,8,0,0),mode='reflect'),k.view(1,1,1,-1).expand(3,1,1,17),groups=3)
    x=F.conv2d(F.pad(x,(0,0,8,8),mode='reflect'),k.view(1,1,-1,1).expand(3,1,17,1),groups=3)
    clean=F.interpolate(x,scale_factor=.25,mode='bilinear',align_corners=False)[0]
    return _observe(clean,gen).float()/255
for sigma in [1.6,2.0,2.4]:
    score=[]
    for a in R.fit_hr()[SPLIT:]:
        h,w=a.shape[:2];y=h//16*8-256;x=w//16*8-256
        hr=a[y:y+512,x:x+512]
        z=inputs(hr,sigma)
        with torch.autocast('cuda',dtype=torch.float16):
            score.append([R.psnr_y(net(z[None].contiguous(memory_format=torch.channels_last))[0].float(),R.to_t(hr),border=16) for net in nets])
    sc=np.asarray(score)
    print('HR sigma',sigma,'Y-PSNR mean original / edited',sc.mean(0),'mean gain',np.diff(sc).mean(),flush=True)
