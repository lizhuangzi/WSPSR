import numpy as np
import torch
import resolve as R
from adapt import setup,images
from degrade import degrade
from checks import predict,networks
import torch.nn.functional as F

def phase(img):
    x=R.to_t(img)[:,2:-2,2:-2]
    hi=x-F.avg_pool2d(F.pad(x[None],(1,1,1,1),mode='reflect'),3,1)[0]
    e=torch.stack([hi[:,r::2,c::2].square().mean((1,2)) for r in range(2) for c in range(2)])
    return (e.max(0).values/e.min(0).values.clamp_min(1e-12)).log10().cpu().numpy()

def native(x):
    return torch.cat([x[0,::2,::2].flatten(),x[1,1::2,::2].flatten(),x[1,::2,1::2].flatten(),x[2,1::2,1::2].flatten()])

def main():
    setup()
    nets=networks()
    rows=[]; phases=[]
    for i,lr in enumerate(R.targets()):
        full=R.to_t(lr);res=[];ph=[phase(lr)]
        for n in nets:
            sr=R.to_img(predict(n,lr))
            err=255*(R.to_t(degrade(sr))-full)[:,4:-4,4:-4]
            err=native(err)
            res.append([float(err.square().mean().sqrt()),float(err.mean())])
            ph.append(phase(R.bicubic(sr)))
        rows.append(res);phases.append(ph)
        print(i,np.array(res).round(3).tolist(),flush=True)
    print("target mean RMSE and bias",np.mean(rows,0))
    print("five excluded from the weight loss",np.mean(np.asarray(rows)[::4],0))
    print("target input and bicubic reprojection of original/edited output phase",np.mean(phases,0))
    hrs=images()[40:]
    print("ordinary held-out phase",np.mean([phase(R.bicubic(h)) for h in hrs],0))
    pp=R.profile(R.targets());qq=R.profile([degrade(h) for h in images()[:40]])
    bb=R.profile([R.bicubic(h) for h in images()[:40]])
    zz=[]
    for k in pp:
        m=pp[k];a=qq[k];b=bb[k]
        z=(a.mean()-m.mean())/(a.var(ddof=1)/len(a)+m.var(ddof=1)/len(m)+1e-12)**.5
        zz.append(z)
        print(k,*(round(v,3) for v in [m.mean(),a.mean(),b.mean(),z]))
    print("mean abs z",np.abs(zz).mean(),flush=True)
if __name__=='__main__':main()
