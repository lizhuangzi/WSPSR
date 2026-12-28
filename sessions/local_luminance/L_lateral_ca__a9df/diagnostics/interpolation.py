import torch, resolve as R, numpy as np
import torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=4,suppress=True,linewidth=170)
def score(im):
    x=R.to_t(im)[None]
    h,w=x.shape[-2:]
    yy,xx=torch.meshgrid((torch.arange(h,device='cuda')+.5)*2/h-1,(torch.arange(w,device='cuda')+.5)*2/w-1,indexing='ij')
    grid=torch.stack((xx,yy),dim=-1)[None]
    hp=lambda t:t-F.avg_pool2d(F.pad(t,(2,2,2,2),'reflect'),5,1)
    g=x[:,1:2]
    result=[]
    for c,sgn in [(0,-1),(2,1)]:
        y=x[:,c:c+1]; y=hp(y)
        scores=[]
        for mag in [.010,.011,.012,.013,.014]:
            for mode in ['bilinear','bicubic']:
                z=hp(F.grid_sample(g,grid*(1+sgn*mag),align_corners=False,mode=mode,padding_mode='reflection'))
                # correlation of local details excludes color offsets and accommodates local gain
                pool=lambda t:F.avg_pool2d(t,16,16)
                corr=(pool(y*z)/(pool(y*y)*pool(z*z)+1.e-13).sqrt()).flatten()
                ok=(pool(y*y).flatten()>.0003)&(pool(z*z).flatten()>.0003)
                scores.append(float(corr[ok].quantile(.75)) if ok.any() else 0.)
        result.append(scores)
    # blue mirror or replication at corners?
    v=x[0,2].T
    diff=torch.stack([(v[i+1]-v[i]).square().mean().sqrt() for i in range(6)])
    edge = [float(k/diff[-1].clamp(min=.0001)) for k in diff]
    return result,edge
for k,imgs in [('real',R.targets()),('model',[degrade(h) for h in R.fit_hr(20)])]:
    v,e=zip(*[score(a) for a in imgs])
    print(k,'local aligned correlation both interpolations per scale',np.mean(v,0),'blue left derivative by column',np.median(e,0))

