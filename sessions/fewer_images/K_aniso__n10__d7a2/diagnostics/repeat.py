import numpy as np, torch, resolve as R
import torch.nn.functional as F
T=R.targets()
np.set_printoptions(precision=3,suppress=True)
def survey(data):
 rows=[]
 for a in data:
  x=R.to_t(a)[None]*255
  hp=x-F.avg_pool2d(x,3,1,1)
  sd=F.avg_pool2d(hp.square(),7,1,3).sqrt()
  z=(hp/(sd+.25))[:,:,:260,4:-4]
  rows.append(z[...,4:,:])
 t=torch.cat(rows)
 for c in range(3):
  z=t[:,c].flatten(1)
  print((z@z.T/(z.square().sum(-1).sqrt()[:,None]*z.square().sum(-1).sqrt())).cpu().numpy())
survey(T)

