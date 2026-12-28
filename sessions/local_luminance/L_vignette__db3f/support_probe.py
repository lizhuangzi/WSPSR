import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from adapt import gain_map
from degrade import degrade
def report(ims,label):
    rows=[]
    for a in ims:
        c=R.to_t(a);v=c.amax(0);h,w=v.shape;g=gain_map(h,w)
        stat=[]
        for mask in [v>252/255,v>g+1.5/255,v>g+.02]:
            # Eighty LR pixels is about the radius of the wide context field.
            near=F.max_pool2d(mask.float()[None,None],(1,161),1,(0,80))
            near=F.max_pool2d(near,(161,1),1,(80,0))
            stat += [float(mask.float().mean()),float(near.mean())]
        rows.append(stat)
    s=np.array(rows);print(label,'proportion images positive',np.round((s[:,::2]>0).mean(0),3),'mean pixel fraction and fraction within 80 pixels',np.round(s.mean(0),4),'near-white individual fractions',np.round(s[:,0],4),flush=True)
report(R.targets(),'real')
hs=R.fit_hr(38)
report([degrade(h) for h in hs],'modeled')
report([R.bicubic(h) for h in hs],'bicubic')
R.compare(degrade,20)

