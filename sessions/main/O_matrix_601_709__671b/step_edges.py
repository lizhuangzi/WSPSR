import numpy as np
import torch
import resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def widths(a):
    c=R.to_t(a)
    y=(c*c.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
    out=[]
    for z in (y,y.T):
        s=z.unfold(1,15,1)
        left=s[:,:,:3].mean(2)
        right=s[:,:,-3:].mean(2)
        amp=(right-left)
        p=(s-left[:,:,None])/(amp[:,:,None]+1e-7)
        d=p.diff(dim=2)
        ok=(amp.abs()>.12)&(p[:,:,:3].abs().amax(2)<.035)&((p[:,:,-3:]-1).abs().amax(2)<.035)
        ok&=(d.argmax(2)==7)&(p.amax(2)<1.20)&(p.amin(2)>-.20)
        ok[1:-1]&=((p[2:,:,6:10]-p[:-2,:,6:10]).abs().mean(2)<.12)
        profiles=p[ok][:,3:13]
        out.append(profiles)
    return out
for lab,imgs in [('target',R.targets()),('model',[degrade(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr(38)])]:
    measures=[widths(a) for a in imgs]
    for orient,coll in enumerate(zip(*measures)):
        p=torch.cat(coll)
        print(lab,orient,'edges',list(map(len,coll)))
        peak=p.diff(dim=1).amax(1)
        print('pcts',torch.quantile(peak,peak.new_tensor([.25,.5,.9,.97,.99,.999])).cpu().numpy())
        for lo,hi in [(0,.3),(.85,.90),(.95,.98),(.99,1.)]:
            cut=torch.quantile(peak,peak.new_tensor([lo,hi]))
            print('profile',lo,p[(peak>=cut[0])&(peak<=cut[1])].median(0).values.cpu().numpy())
        if lab=='target':
            for i in [0,2,17]:
                pp=coll[i]
                if len(pp)>0:
                    ix=pp.diff(dim=1).amax(1).argsort()
                    print('t',i,'sharp profiles',pp[ix[-4:]].cpu().numpy())

