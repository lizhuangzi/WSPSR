import torch
import torch.nn.functional as F
import resolve as R
import numpy as np
np.set_printoptions(suppress=True,precision=2,linewidth=160)
def summarize(a):
    x=R.to_t(a)[None]*255
    # Non-overlapping 8x8 tiles. Estimate signal by low-frequency energy,
    # then measure high-frequency sigma in independently selected flat tiles.
    h,w=x.shape[-2:]
    v=x[:,:,:h//8*8,:w//8*8].unfold(2,8,8).unfold(3,8,8).reshape(-1,8,8)
    m=v.mean((1,2))
    u=torch.arange(8,device='cuda')
    c=torch.cos(torch.pi/8*(u+.5)[None,:]*u[:,None])*.5
    c[0]/=2**.5
    d=(c@v@c.T)
    lo=d[:,0,1:3].square().sum(1)+d[:,1:3,0].square().sum(1)+d[:,1,1].square()
    hi=d[:,4:,4:].square().mean((1,2))
    ans=[]
    for low,high in [(8,25),(25,50),(50,90),(90,140),(140,180),(180,215),(215,239),(239,250)]:
        mask=(m>low)&(m<high)
        if mask.sum()<15:
            ans.append(np.nan)
            continue
        mask &= lo<torch.quantile(lo[mask],.2)
        ans.append(float(hi[mask].mean().sqrt()))
    mask=(m>25)&(m<220)
    mask &= lo<torch.quantile(lo[mask],.12)
    spec=d[mask].square().mean(0).sqrt()
    highpass=d[mask,5:,5:].flatten()
    return ans,spec.cpu().numpy(),float((highpass**4).mean()/highpass.square().mean()**2)
T=R.targets()
S=[summarize(a) for a in T]
print('noise by level',np.asarray([s[0] for s in S]))
print('dct flat',np.mean([s[1] for s in S],0),'kurt',np.mean([s[2] for s in S]))
for i,a in enumerate(T):
    x=R.to_t(a)*255
    mean=F.avg_pool2d(x[None],9,1)[0]
    print(i, 'mean tails',np.round(torch.quantile(mean.flatten()[::4],torch.tensor([.0001,.001,.99,.999,.9999],device='cuda')).cpu().numpy(),1))
