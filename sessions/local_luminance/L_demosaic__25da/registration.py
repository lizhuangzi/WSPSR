import torch
import torch.nn.functional as F
import numpy as np
import resolve as R
from model_probe import mosaic

def candidate(a,offset,boundary):
    x=R.to_t(a)[None]
    offset=float(offset)
    t=torch.arange(-8,10,device='cuda')-offset
    g=torch.softmax(-.5*(t/2)**2,0)
    k=(g[:,None]*g[None,:]).expand(3,1,18,18)
    p=F.pad(x,(8,9,8,9),mode=boundary)
    lr=F.conv2d(p,k,groups=3,stride=4)[0]
    return R.to_img(mosaic(lr))

def side(im):
    g=R.to_t(im)[1]*255
    n,m=g.shape
    pos=(torch.arange(n,device='cuda')[:,None]+torch.arange(m,device='cuda')[None,:])%2==1
    result=[]
    for u,mask in ((g,pos),(g.T,pos.T)):
        # Average along, but never across, the boundary. Both green parities
        # have equal total weight away from the ends.
        x=F.avg_pool2d((u*mask)[None,None],(16,1),1)[0,0]*2
        dd=[]
        for s in (x,x.flip([1])):
            d=s[:,1:13]-s[:,:12]
            # Local scale from interior alone; cap influence of high-contrast scene edges.
            scale=(d[:,1:8].abs().mean(1)+1)
            v=(d.abs()/scale[:,None]).clamp(max=4)
            dd.append(float(v[:,0].mean()/v[:,2:6].mean().clamp_min(.01)))
        result.extend(dd)
    return result
def main():
    hrs=[a[:a.shape[0]//8*8,:a.shape[1]//8*8] for a in R.fit_hr(40)]
    for config in [('target',''),(1.5,'replicate'),(1.5,'reflect'),(0,'reflect'),(0,'replicate')]:
        ds=R.targets() if config[0]=='target' else [candidate(h,*config) for h in hrs]
        z=np.array([side(a) for a in ds]); pos=(z[:,0]+z[:,2])/2;neg=(z[:,1]+z[:,3])/2
        keep=(z.min(1)>.15)&(z.max(1)<2.5)
        e=np.log(pos[keep]/neg[keep])
        print(config,"all side medians",np.median(z,0).round(3),"usable",len(e),"log leading/trailing ratio: mean SE median",
              np.round([e.mean(),e.std(ddof=1)/np.sqrt(len(e)),np.median(e)],3),flush=True)
if __name__=='__main__':main()
