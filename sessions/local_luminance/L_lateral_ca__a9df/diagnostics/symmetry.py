import torch, numpy as np, resolve as R
from degrade import degrade
np.set_printoptions(precision=4,suppress=True)
def fit_width(img):
    # Reflect the two blue edge columns into the observed interior, minimizing
    # their difference across the entire height, excluding the corners.
    x=R.to_t(img)[2]*255
    e=[]
    for v in [x,x.flip([1]),x.T,x.T.flip([1])]:
        w=v.shape[1]
        if w<240:continue
        v=v[8:-8].T
        q=torch.linspace(.010,.014,161,device='cuda')
        # Continuous mirror axis in the output pixel coordinate system.
        phase=q*(w-1)/(1+q)
        cols=torch.arange(2,device='cuda')[:,None]
        pos=phase-cols
        u=pos.floor().long()
        ref=torch.lerp(v[u],v[u+1],(pos-u)[...,None])
        residual=(ref-v[:2,None])
        detail=(v[u+1]-v[u]).abs().mean((0,2)).clamp(min=.3)
        ratio=residual.abs().mean((0,2))/detail
        idx=int(ratio.argmin())
        e.append([w,float(q[idx]),float(phase[idx]),float(ratio[idx]),float(residual[:,idx].square().mean().sqrt())])
    return e
for name,images in [('target',R.targets()),('model',[degrade(h) for h in R.fit_hr(20)])]:
    fits=np.array(sum([fit_width(im) for im in images],[]))
    print(name,'scale, symmetry-axis*2, normalized residual, residual in levels')
    for w in [510,338,336,288,266]:
        part=fits[fits[:,0]==w,1:]
        if len(part):print(w,len(part),np.median(part,0))
    print(name,'overall',np.quantile(fits[:,1:],[.1,.5,.9],axis=0))

