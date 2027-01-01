import torch, numpy as np, resolve as R
import torch.nn.functional as F
x=(R.to_t(R.targets()[0])*255).round()
r=x[0:1,None]
for k in [3,5,7,9]:
 m=F.max_pool2d(r,k,1,k//2)
 print('window',k)
 for lo,hi in [(0,4),(4,10),(10,25),(25,60),(60,120),(120,256)]:
    mask=(m>=lo)&(m<hi)&(r<=2)
    count=int(mask.sum())
    if count: print(lo,count,np.round((torch.bincount(r[mask].long(),minlength=3).float()/count).cpu().numpy(),4))
# Inspect actual x/y cuts across two steep red edges
for row in [190,200,210,220,230]:
 for c in [int(74.43+.078*(row-235)), int(441.23-.052*(row-235))]:
    print(row,c,x[0,row,c-5:c+7].cpu().numpy().astype(int))
# Compute kernel response likelihood using red pixels that can only be sky for these straight transitions.
for b,s,d in [(74.43,.078,-1),(90.78,.073,1),(425.23,-.046,-1),(441.23,-.052,1)]:
 y=torch.arange(185,285,device='cuda')
 pos=b+s*(y-235.)
 dist=d*(torch.arange(x.shape[2],device='cuda')[None]-pos[:,None])
 for lo in [1.,1.5,2.,2.5,3.,4.]:
    v=x[0,y][(dist>=lo)&(dist<lo+.5)]
    print(round(b),lo,round(float(v.mean()),2),int((v==0).sum()),len(v))

