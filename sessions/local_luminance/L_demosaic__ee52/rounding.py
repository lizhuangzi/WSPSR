import torch, numpy as np, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True)
for i,a in enumerate(R.targets()):
    x=(R.to_t(a)*255).round()
    def summary(c,axis,r,k):
        z=x[c]
        p=(z.roll(1,axis)+z.roll(-1,axis))/2
        u=z[4+r:-4:2,4+k:-4:2];v=p[4+r:-4:2,4+k:-4:2]
        d=(u-v);return [float((d==0).float().mean()),float((d==.5).float().mean()),float((d==-.5).float().mean()),float(d.abs().max()),float((v.round()==u).float().mean())]
    cols=x[:,1:-1,[0,-1]]-x[:,1:-1,[1,-2]]
    rows=x[:,[0,-1],1:-1]-x[:,[1,-2],1:-1]
    print(i,'red,h',np.round(summary(0,1,0,1),3),'blue,h',np.round(summary(2,1,1,0),3),'border',float(cols.abs().mean()),float(rows.abs().mean()))

