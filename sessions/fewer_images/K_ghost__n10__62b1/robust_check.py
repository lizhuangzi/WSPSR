import torch, numpy as np, resolve as R
import torch.nn.functional as F
from adapt import psnr_error
from degrade import KERNEL
h=R.fit_hr()[38:];net=R.load().to(memory_format=torch.channels_last)
edit=R.load().to(memory_format=torch.channels_last)
edit.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
y,x=torch.meshgrid(*[torch.arange(-7,8,device='cuda')]*2,indexing='ij')
def kernel(px,py,dx,dy,w,s1,s2,r):
    def g(cx,cy,s):
        u=(x-cx)/s;v=(y-cy)/s
        z=torch.exp(-.5*(u*u+v*v-2*r*u*v)/(1-r*r));return z/z.sum()
    return (1-w)*g(px,py,s1)+w*g(px+dx,py+dy,s2)
kernels=[torch.tensor(KERNEL,device='cuda'),
         kernel(-1.4,-.5,4.6,3.6,.27,1.,.75,.3),
         kernel(0.,.6,4.6,3.6,.27,1.,.75,.3),
         kernel(-.75,0,4.6,3.8,.21,1.2,.65,.8),
         kernel(-.75,0,4.,4.,.30,1.,1.,0.)]
vals=[]
for hr in h:
    H,W=hr.shape[:2];a=R.to_t(hr[(H-560)//2:(H-560)//2+560,(W-560)//2:(W-560)//2+560])
    o=F.conv2d(F.pad(a[:,None],[7]*4,mode='reflect'),torch.stack(kernels)[:,None],stride=4).transpose(0,1)
    o=o.mul(255).round().div(255).contiguous(memory_format=torch.channels_last)
    row=[]
    for m in (net,edit):
        with torch.autocast('cuda',dtype=torch.float16):
            sr=m(o).float()
        row.append((10*torch.log10(255**2/psnr_error(sr[:,:,12:-12,12:-12],a[None,:,12:-12,12:-12]))).cpu().numpy())
    vals.append(row)
s=np.array(vals);print('camera stress: central, XY- , XY+ , narrow, diagonal LR-like')
print('means base / edit',s.mean(0),'gains',(s[:,1]-s[:,0]).mean(0))
exec(open('work/stress.py').read()) if __import__('os').path.exists('work/stress.py') else None

exec(open('work/ink_guard.py').read())

# Retire the training-only checkpoint after verification of the selected state.
import json
from pathlib import Path
with open('work/adapt-progress.json') as f:
    finished=json.load(f)['polished']
with open('work/final-check.json') as f:
    held=np.asarray(json.load(f)['held'])
if finished and (held[:,3]-held[:,2]).mean()>=-1.0:
    Path('work/adapt-latest.pt').unlink(missing_ok=True)
    Path('thumbs.jpg').unlink(missing_ok=True)
print('selected state retained',Path('submission/edited.pt').stat().st_size,'bytes')

