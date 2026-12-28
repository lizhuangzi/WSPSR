import json
import numpy as np
import torch
import resolve as R
from adapt import Evidence,Ceiling,gain_map,position,move_field,UNIT
from degrade import degrade

def project(a,head,det,bound):
    x=R.to_t(a)[None];h,w=x.shape[-2:]
    e=det(head(x)).detach()
    tab=torch.arange(1,max(h,w)+2,device='cuda').clamp(max=108)*UNIT
    co=position(tab,h,w,0,0,h,w)
    peak=x.amax(1,keepdim=True)
    flag=12*(peak-bound(co[None])-.008).relu()
    high=(peak-.978).relu()/.022
    def spread(t,direction):
        neg,pos=t,t
        z=torch.zeros_like(t)
        dy,dx=direction
        for _ in range(8):
            z+=(neg+pos)/16
            neg=move_field(neg,-dy,-dx);pos=move_field(pos,dy,dx)
        return z
    reg=(gain_map(h,w)<.95)[::6,::6].cpu().numpy()
    vals=[]
    for diag in [False,True]:
        d1,d2=((12,12),(12,-12)) if diag else ((0,12),(12,0))
        ones=spread(spread(torch.ones_like(e),d1),d2)
        score=spread(spread(e,d1),d2)/ones.clamp_min(.001)
        highscore=spread(spread(high,d1),d2)/ones.clamp_min(.001)
        flags=spread(flag,d2)/(spread(torch.ones_like(e),d2).clamp_min(.001))
        small=[t[0,0,::6,::6].cpu().numpy()[reg] for t in [score,highscore,flags]]
        vals.append(np.stack(small))
    return vals

def main():
    state=json.load(open('work/adaptation.json'))
    n=R.load();n.load_state_dict(torch.load('work/learning.pt',map_location='cuda',weights_only=True))
    det=Evidence().cuda();det.load_state_dict(torch.load('work/detector3.pt',map_location='cuda',weights_only=True))
    bound=Ceiling().cuda();bound.load_state_dict(torch.load('work/ceiling.pt',map_location='cuda',weights_only=True))
    hs=R.fit_hr(38)
    dst=[]
    for images in [[degrade(h) for h in hs],[R.bicubic(h) for h in hs],R.targets()]:
        q=[project(a,n.model[0],det,bound) for a in images]
        dst.append([np.concatenate([p[k] for p in q],1) for k in range(2)])
    for d in [0,1]:
        for k,j in [(0,0),(6,4),(12,8),(24,12)]:
            p,c,r=[a[d][0]-k*a[d][1]-j*a[d][2] for a in dst]
            th=np.quantile(c,[.5,.75,.90])
            print('diag',d,'high,flag',k,j,'modeled/real recall at clean FPR .5/.25/.1',np.round([[(v>t).mean() for t in th] for v in [p,r]],3),flush=True)
main()
