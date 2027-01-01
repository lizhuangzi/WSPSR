import numpy as np, torch
import resolve as R
from degrade import degrade


def relative_transfer(im):
    x = R.to_t(im)
    p=x.unfold(1,64,32).unfold(2,64,32).reshape(3,-1,64,64)
    win=torch.hann_window(64,device='cuda')
    z=torch.fft.fft2((p-p.mean((2,3),keepdim=True))*win[:,None]*win[None,:])
    f=torch.fft.fftfreq(64,device='cuda')
    v,u=torch.meshgrid(f,f,indexing='ij')
    r=(v*v+u*u).sqrt()
    ans=[]
    for c in (0,2):
        for horizontal in (True,False):
            ray=(v.abs()<u.abs()*.65) if horizontal else (u.abs()<v.abs()*.65)
            def band(lo,hi):
                mask=ray&(r>=lo)&(r<hi)
                auto=z[[1,c]][:,:,mask].abs().square().mean(2)
                cross=(z[1,:,mask]*z[c,:,mask].conj()).mean(1)
                coh=cross.abs().square()/auto.prod(0).clamp_min(1e-9)
                return (auto[1].clamp_min(1e-9)/auto[0].clamp_min(1e-9)).log10(),coh,auto[0]
            low,cl,power=band(.08,.20)
            high,ch,_=band(.31,.49)
            keep=(cl>.8)&(ch>.65)&(power>.5)&(low.abs()<.4)
            if keep.sum()<4:
                keep=(cl>.65)&(ch>.60)&(power>.1)
            ans.append(float((high-low)[keep].median()) if keep.any() else np.nan)
    return ans
ts=R.targets()
hs=[h for i,h in enumerate(R.fit_hr()) if i%4!=3]
for name,ims in [('source',ts),('simulation',[degrade(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in hs])]:
    a=np.array([relative_transfer(v) for v in ims])
    print(name, 'means R/G horizontal,vertical B/G horizontal,vertical', np.nanmean(a,axis=0).round(3),'SE', (np.nanstd(a,axis=0)/np.isfinite(a).sum(0)**.5).round(3))
    if name=='source':print(a.round(3))
