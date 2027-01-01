import numpy as np,torch,resolve as R
import torch.nn.functional as F
x=(R.to_t(R.targets()[0])*255).round()
for s,z in [('top',x),('left',x.transpose(1,2)),('right',x.flip([2]).transpose(1,2)),('interior',x[:,16:60])]:
 z=z[:,:20,8:-8]
 ok=F.max_pool1d(z[0:1].amax(1,keepdim=True),9,1,4)[0,0]<4
 d=z[:,:,2:]+z[:,:,:-2]-2*z[:,:,1:-1]
 da=d[:,:,ok[1:-1]]
 for a in [da[:,0,:], da[:,1:10,:].flatten(1)]:
    print(s,'cov',np.round(torch.cov(a).cpu().numpy(),3),'corr',np.round(torch.corrcoef(a).cpu().numpy(),2))
# For phase-dependent covariance, whiten near-black red by subtracting its
# prediction from G,B highpass. Estimate the residual variance at the first row.

