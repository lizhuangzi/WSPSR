import torch
import torch.nn.functional as F
import numpy as np
import resolve as R
from model_probe import mosaic
np.set_printoptions(precision=4,suppress=True)
def main():
    print("format borders interpolation: reflection, normalized truncated, periphery copied; signed tie (r,g,b)")
    for i,a in enumerate(R.targets()):
        u=R.to_t(a)*255
        y,x=torch.meshgrid(torch.arange(u.shape[1],device='cuda'),torch.arange(u.shape[2],device='cuda'),indexing='ij')
        bd=(x==0)|(y==0)|(x==u.shape[2]-1)|(y==u.shape[1]-1)
        m=torch.stack([(x%2==0)&(y%2==0),(x+y)%2==1,(x%2==1)&(y%2==1)]).float()
        k=torch.tensor([[[1,2,1],[2,4,2],[1,2,1]],[[0,1,0],[1,4,1],[0,1,0]],[[1,2,1],[2,4,2],[1,2,1]]],device='cuda').float()[:,None]
        normalized=F.conv2d((u*m)[None],k,padding=1,groups=3)[0]/F.conv2d(m[None],k,padding=1,groups=3)[0]
        e=(mosaic(u)-u)
        border=[float(e[:,bd].abs().mean()),float((normalized-u)[:,bd].abs().mean()),float((u[:,1:-1,1]-u[:,1:-1,0]).abs().mean())]
        tie=e*(1-bd.float())
        r=(tie.abs()>.49)&(tie.abs()<.51)
        print(i,np.round(border,4),"even @ties",np.round([float((u[j][r[j]]%2==0).float().mean()) for j in range(3)],3),"bias",np.round([float(tie[j][r[j]].mean()) for j in range(3)],4))
if __name__=="__main__":main()
