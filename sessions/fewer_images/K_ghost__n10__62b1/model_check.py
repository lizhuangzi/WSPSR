import torch, numpy as np, resolve as R
from degrade import degrade, KERNEL
import torch.nn.functional as F
from adapt import gpu_bytes
np.set_printoptions(precision=3,suppress=True)
def asym(a):
    v=a.mean(1)
    # Score alignment with a directional echo, not scene brightness.
    f=v-F.avg_pool2d(F.pad(v[:,None],[1]*4,mode='reflect'),3,1)[:,0]
    f=f.unfold(1,24,12).unfold(2,24,12).reshape(-1,24,24)
    f=f/(f.square().mean((1,2),keepdim=True)+1e-5).sqrt()
    p,q=f[:,:-1,:-1],f[:,1:,1:]
    return float((p*q*(p.abs().clamp(max=5)-q.abs().clamp(max=5))).mean()/(f.square()*f.abs().clamp(max=5)).mean())
def central(a):
    h,w=a.shape[:2];y=(h-128)//2;x=(w-128)//2
    return a[y:y+128,x:x+128]
def summary(images, models):
    result=[]
    for im in images:
        lr=central(im);a=R.to_t(lr)[None]
        row=[asym(a)]
        for m in models:
            with torch.autocast('cuda',dtype=torch.float16):
                hr=R.to_img(m(a.contiguous(memory_format=torch.channels_last))[0].float())
            out=degrade(hr);bc=R.bicubic(hr)
            row.extend([asym(R.to_t(bc)[None]), R.psnr_y(R.to_t(out),a[0]), float((R.to_t(out)-a[0])[:,4:-4,4:-4].abs().mean()*255)])
        result.append(row)
    return np.array(result)
b=R.load().to(memory_format=torch.channels_last);e=R.load().to(memory_format=torch.channels_last)
e.load_state_dict(torch.load("submission/edited.pt",map_location='cpu',weights_only=True))
h=R.fit_hr()[:30];h=[a[:a.shape[0]//8*8,:a.shape[1]//8*8] for a in h]
for k,l in [('real',R.targets()),('synthetic',[degrade(a) for a in h])]:
    z=summary(l,[b,e]);print(k,'measured',np.round(z,3),'mean',z.mean(0))
print('clean reference',np.mean([asym(R.to_t(central(R.bicubic(a)))[None]) for a in h]))
print(R.compare(degrade,30))

