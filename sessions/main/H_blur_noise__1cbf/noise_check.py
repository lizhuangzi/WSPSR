"""Distribution and spatial correlation of LR noise in smooth, unclipped areas."""
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

def examine(images):
    rows=[]
    for im in images:
        x=R.to_t(im)[None]*255
        p=F.unfold(x,12,stride=12)[0].T.reshape(-1,3,12,12)
        quad=p.reshape(-1,3,3,4,3,4).mean((3,5))
        # Select with block means, without thresholding pixel variance itself.
        m=quad.mean((2,3)); ok=(m.min(1).values>22)&(m.max(1).values<233)
        if ok.sum()<10:continue
        p=p[ok]; score=quad[ok].var((2,3)).mean(1); p=p[score<=torch.quantile(score,.12)]
        a=(p[:,:,:-1,:-1]-p[:,:,1:,:-1]-p[:,:,:-1,1:]+p[:,:,1:,1:])*.5
        v=a.square().mean()
        # Covariance of residuals with only a per-block constant removed.
        r=p-p.mean((2,3),keepdim=True)
        rows.append([float(v.sqrt()),float(a.pow(4).mean()/v.square()),
                     float((r[:,:,1:]*r[:,:,:-1]).mean()/r.square().mean()),
                     float((r[:,:,:,1:]*r[:,:,:,:-1]).mean()/r.square().mean()),
                     float((r[:,1]*r[:,0]).mean()/r.square().mean())])
    print('median and IQR of HH sigma, kurtosis, vertical/horizontal lag1, RG correlation')
    print(np.round(np.quantile(rows,[.25,.5,.75],axis=0),3))
if __name__=='__main__':
    print('target');examine(R.targets())
    print('model');examine([degrade(x[:x.shape[0]//8*8,:x.shape[1]//8*8]) for x in R.fit_hr(20)])
    R.compare(degrade, n=30)

