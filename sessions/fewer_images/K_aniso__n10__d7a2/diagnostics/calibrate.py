import math, numpy as np, torch, resolve as R
import torch.nn.functional as F
from infer import Est,bank,patches,make,B,P
torch.set_grad_enabled(False)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
net=Est().cuda();net.load_state_dict(torch.load('work/est.pt'))
H=bank(R.fit_hr(36));T=bank(R.targets())
def pred(x):
 y=net(x)
 # remove effect of orientation prior by 4-way rotation and mirror on prediction
 y2=net(x.transpose(2,3))[:,[1,0,2,3,5,4,6,7,9,8,10,11,13,12,14,15,16,17,18]]
 y3=net(x.flip([-1]))[:,[0,1,3,2,4,5,7,6,8,9,11,10,12,13,15,14,16,17,18]]
 return (y+y2+y3)/3
def feat(x):
 p=pred(x); q=p[:,:16].reshape(-1,4,4)
 # use median slope differences in flipped pair to cancel content orientation: other side retained!
 return torch.cat([q.mean(-1),q[:,:,0]-q[:,:,1],q[:,:,2]-q[:,:,3],p[:,16:]],1)
ts=torch.stack([feat(patches([a],P,450)).mean(0) for a in T])
print('features',ts.cpu().numpy());tar=ts.mean(0); print('target',tar)
# measure synthetic prediction bias by fitting surrogate polynomials for different kernel families
from itertools import product
Y=[];X=[]
for kind in range(4):
 for a,b,ang,g,m,n in [(np.random.uniform(.22,2.1),np.random.uniform(.18,1.45),np.random.uniform(.05,.8),np.random.uniform(.88,1.6),np.random.uniform(.85,2.1),np.random.uniform(0,.7)) for _ in range(180)]:
  ax=max(a,b);ay=min(a,b)
  case=(kind,ax,ay,ang,g,m,n)
  # same patches for each measurement, rotated in HR before degradation
  import infer
  infer.rng.seed(220)
  with torch.no_grad():
   v=torch.stack([feat(make(H,B,case)[0]).mean(0) for _ in range(8)]).mean(0)
  Y.append(v.cpu().numpy());X.append(case)
from scipy.optimize import least_squares
from itertools import combinations_with_replacement
def poly(x):
 return np.stack([np.ones(len(x))]+[np.prod(x[:,c],axis=1) for degree in [1,2,3] for c in combinations_with_replacement(range(x.shape[1]),degree)],axis=1)
X=np.array(X);Y=np.array(Y)
for kind in range(4):
 i=X[:,0]==kind;x=X[i,1:];y=Y[i]
 A=poly(x)
 reg=np.linalg.solve(A.T@A+np.eye(A.shape[1])*.002,A.T@y)
 sd=np.maximum(ts.std(0).cpu().numpy()/3,[.01]*12+[.015,.012,.05])
 def err(v):
  pred=(poly(np.array(v)[None]) @ reg)[0]
  return (pred-tar.cpu().numpy())/sd
 res=least_squares(err,[1.5,.8,.4,1.2,1.3,.15],bounds=([.15,.1,0,.8,.8,0],[2.4,1.8,1.,1.8,2.3,.8]))
 print('fit',kind,res.x,'errs',np.round(res.fun,2),'norm',np.linalg.norm(res.fun))
np.savez('work/calibration.npz',X=X,Y=Y,ts=ts.cpu().numpy())


