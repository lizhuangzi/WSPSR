import numpy as np, torch, resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True)
for tag,ims in [('target',R.targets()),('model',[degrade(h) for h in R.fit_hr(30)])]:
    for side in ['left','right','top','bottom']:
        v=[];w=[]
        for im in ims:
            x=R.to_t(im)[2]
            if side in ['left','right']:x=x.T
            if side in ['right','bottom']:x=x.flip([0])
            if not 507<=x.shape[0]<=513:continue
            x=x[:,8:-8]
            ref=(x[8]-x[9]).square().mean().clamp(min=1.e-8)
            v.append([float(((x[0]-x[i]).square().mean()/ref).sqrt()) for i in range(1,10)])
            w.append([float(((x[1]-x[i]).square().mean()/ref).sqrt()) for i in range(2,10)])
        if v:print(tag,side,len(v),'0 vs 1..9',np.median(v,axis=0),'1 vs 2..9',np.median(w,axis=0))

