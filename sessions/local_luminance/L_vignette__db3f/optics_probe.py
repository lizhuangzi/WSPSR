import numpy as np
import torch
import resolve as R
def signature(ims,label):
    rows=[]
    for im in ims:
        c=R.to_t(im)
        _,h,w=c.shape; n=32
        coord=torch.meshgrid(torch.arange(h,device=c.device)-(h-1)/2,torch.arange(w,device=c.device)-(w-1)/2,indexing='ij')
        coords=torch.stack(coord)[...,n//2:h-n//2+1:16,n//2:w-n//2+1:16].reshape(2,-1).T
        r=coords.norm(dim=1)/(np.hypot(w,h)/2); d=coords/coords.norm(dim=1,keepdim=True).clamp_min(.01)
        p=c.unfold(1,n,16).unfold(2,n,16).reshape(3,-1,n,n)
        win=torch.hann_window(n,device=c.device); f=torch.fft.fft2((p-p.mean((-2,-1),keepdim=True))*win[:,None]*win[None,:])
        fy,fx=torch.meshgrid(torch.fft.fftfreq(n,device=c.device),torch.fft.fftfreq(n,device=c.device),indexing='ij');rho=(fx**2+fy**2).sqrt()
        dot=fy[None]*d[:,0,None,None]+fx[None]*d[:,1,None,None]; angle=dot/rho.clamp_min(.001)
        row=[]
        for lo,hi in [(0,.3),(.3,.6),(.6,1)]:
            region=(r>=lo)&(r<hi)
            rad=angle.abs()>.85;tan=angle.abs()<.45
            item=[]
            for ch in [0,1,2]:
                spec=f[ch].abs().square()
                def power(mask):
                    return ((spec*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)).clamp_min(1e-9)
                diff=[]
                for a,b in [(.08,.18),(.32,.49)]:
                    band=(rho>a)&(rho<b)
                    diff.append((power(rad*band)/power(tan*band)).log10()[region].median())
                item.append(float(diff[1]-diff[0]))
            for ch in [0,2]:
                cross=f[ch]*f[1].conj()
                ratio=[]
                for rr in [.15,.30]:
                    mask=(dot>0)&(angle>.75)&(rho>rr-.06)&(rho<rr+.06)
                    q=(cross*mask).sum((1,2));norm=(f[ch].abs()*f[1].abs()*mask).sum((1,2))
                    good=region&(q.abs()>.6*norm)&(norm>norm.median()*.2)
                    ratio.append(float((q.angle()[good]/(2*torch.pi*rr*.93)).median()))
                item+=ratio
            row.append(item)
        rows.append(row)
    print(label,'anis R,G,B / radial displacement RG(low,high),BG(low,high)',np.round(np.array(rows).mean(0),3))
    print(label,'outer each',np.round(np.array(rows)[:,-1,3:],2))
signature(R.targets(),'source')
signature([R.bicubic(h) for h in R.fit_hr(26)],'bicubic')
