import resolve as R, numpy as np, torch
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True)
targets=R.targets()
def inverse(z,dy,dx,w):
    x=z
    for i in range(11):
        x=(z-w*x.roll([dy,dx],[-2,-1]))/(1-w)
    return x
for im in targets:
    z=R.to_t(im)
    rows=[]
    for s in [-1,1]:
        for w in [.2,.25,.3]:
            a=inverse(z,s,s,w)[:,12:-12,12:-12]*255
            outside=torch.maximum(-a,a-255).clamp_min(0)
            dx=a[:,:,1:]-a[:,:,:-1];dy=a[:,1:]-a[:,:-1]
            rows.append([float(outside.max()),float((outside>1.).float().mean()*100),float(dx.abs().mean()+dy.abs().mean())])
    print(np.round(rows,3).T)

