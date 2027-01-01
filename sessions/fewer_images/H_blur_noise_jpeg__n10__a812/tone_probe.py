import resolve as R
import numpy as np
import torch
import cv2
import torch.nn.functional as F
from degrade import degrade

np.set_printoptions(precision=1,suppress=True,linewidth=180)
cv2.setNumThreads(1)

def stats(im):
    x=R.to_t(im)*255
    m=F.avg_pool2d(x,8,4)
    s=(F.avg_pool2d(x**2,8,4)-m**2).clamp_min(0).sqrt()
    # Brightest/darkest sustained patch in each channel and smooth patch modes.
    highlights=m.flatten(1).amax(1)
    shadows=m.flatten(1).amin(1)
    row=[]
    for j in range(3):
        mask=(s[j]<5)&(m[j]>200)
        xj=m[j][mask]
        row.extend([float(len(xj)),torch.quantile(xj,.99).item() if len(xj) else 0])
    y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
    ch=x.max(0).values-x.min(0).values
    features=[float(y.mean()),float(y.std()),*torch.quantile(y.flatten(),torch.tensor([.01,.05,.1,.25,.5,.75,.9,.95,.99],device='cuda')).tolist(),
              float((ch/(x.max(0).values+10)).mean())]
    return np.array([*shadows.tolist(),*highlights.tolist(),*row]),np.array(features)

t=R.targets()
target=np.array([stats(im)[1] for im in t])
print('target floor ceiling and smooth highlights',np.array([stats(im)[0] for im in t]))
print('target features',target,flush=True)
h=R.fit_hr(40)
model=[degrade(np.ascontiguousarray(im[:im.shape[0]//8*8,:im.shape[1]//8*8])) for im in h]
# Compare image-level statistics against finite-sample variation, preserving correlations.
for g in ('.85','1','1.10','1.20','1.30','1.40'):
    f=[]
    for im in model:
        z=R.to_img(R.to_t(im)**float(g))
        f.append(stats(z)[1])
    f=np.array(f)
    sem=np.sqrt(f.var(0,ddof=1)/len(f)+target.var(0,ddof=1)/len(t))
    print('gamma',g,'z',((f.mean(0)-target.mean(0))/sem).round(2))
if True:
    print('model floor ceiling and smooth highlights',np.array([stats(im)[0] for im in model])[:20])
