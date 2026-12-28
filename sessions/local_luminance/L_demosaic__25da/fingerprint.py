import numpy as np
import torch
import resolve as R
from degrade import degrade
from model_probe import mosaic
from optics import down
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=150)

def analyze(ds):
    rows=[];hist=[]
    for a in ds:
        u=torch.as_tensor(a,device='cuda').permute(2,0,1).float()
        s=mosaic(u)
        e=(s-u)[:,2:-2,2:-2];v=u[:,2:-2,2:-2]
        out=[]
        for p in [.25,.5,.75,1]:
            m=e.abs()==p
            out += [float(m.float().mean()),float((v[m]%2==0).float().mean())]
        # Equal-per-image distribution of flat raw samples. A LUT after integer quantization
        # can leave alternating strong and weak histogram bins in otherwise smooth areas.
        xx=u[1,2:-2,2:-2]
        native=(torch.arange(xx.shape[0],device='cuda')[:,None]+torch.arange(xx.shape[1],device='cuda')[None,:])%2==1
        sd=torch.stack([xx-u[1,1:-3,1:-3],xx-u[1,3:-1,3:-1],xx-u[1,1:-3,3:-1],xx-u[1,3:-1,1:-3]]).abs().max(0).values
        hv=torch.bincount(xx[(sd<1.1)&native].long(),minlength=256).float()
        hist.append((hv/(1+F.avg_pool1d(F.pad(hv[None,None],(5,5),'replicate'),11,1)[0,0])).cpu().numpy())
        rows.append(out)
    print("fraction and cond even quarter half 3/4 1",np.nanmean(rows,axis=0))
    h=np.stack(hist).mean(0)
    print('flat histogram excess',h[10:100:2].mean(),h[11:100:2].mean(),'low bins',np.argsort(h[8:245])[:20]+8)
def main():
    hrs=[a[:a.shape[0]//8*8,:a.shape[1]//8*8] for a in R.fit_hr(20)]
    for key in ['target','ours','bic','lr0.55','area:1.6']:
        print(key,flush=True)
        imgs=R.targets() if key=='target' else [degrade(a) if key=='ours' else down(a,key) for a in hrs]
        analyze(imgs)
if __name__=='__main__':main()
