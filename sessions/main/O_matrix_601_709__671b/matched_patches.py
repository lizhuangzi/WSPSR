import torch
import numpy as np
import resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def spectrum(imgs):
    N=64
    w=torch.hann_window(N,device='cuda')
    t=torch.fft.fftfreq(N,device='cuda')
    fy,fx=torch.meshgrid(t,t,indexing='ij')
    rr=(fx**2+fy**2).sqrt()
    angle=torch.atan2(fy,fx).rad2deg()%180
    features, powers, ids=[],[],[]
    for i,a in enumerate(imgs):
        c=R.to_t(a)
        y=(c*c.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
        p=y.unfold(0,N,40).unfold(1,N,40).reshape(-1,N,N)
        v=torch.fft.fft2((p-p.mean((1,2),keepdim=True))*w[:,None]*w).abs().square()
        aa=v.mean((1,2))
        ref=v[:,(rr>.06)&(rr<.12)].mean(1)
        v=v/ref[:,None,None].clamp_min(.00001)
        low=[p.mean((1,2)), (aa+1e-7).log10(), (ref+1e-7).log10()]
        high=[]
        for theta in range(0,180,30):
            mask=(((angle-theta+90)%180)-90).abs()<15
            band=lambda lo,hi: (v[:,mask&(rr>=lo)&(rr<hi)].mean(1)+1e-9).log10()
            low.append(band(.06,.16))
            high.append(torch.stack([band(.16,.23),band(.28,.36),band(.41,.49)],1))
        good=(ref>.05)&(aa>.01)
        features.append(torch.stack(low,1)[good])
        powers.append(torch.stack(high,1)[good])
        ids.append(torch.full((int(good.sum()),),i,device='cuda'))
    return torch.cat(features),torch.cat(powers),torch.cat(ids)
def compare(t,b):
    f,y,i=t
    g,z,j=b
    sd=g.std(0).clamp_min(.1)
    nn=torch.cdist(f/sd,g/sd).topk(40,largest=False)[1]
    delta=z[nn].mean(1)-y
    v=torch.stack([delta[i==k].mean(0) for k in i.unique()])
    return v.mean(0).cpu().numpy(), (v.std(0)/len(v)**.5).cpu().numpy()
if __name__=='__main__':
    tar=spectrum(R.targets())
    hrs=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for h in R.fit_hr(38)]
    for lab,fn in [('bicubic',R.bicubic),('model',degrade)]:
        r=compare(tar,spectrum([fn(a) for a in hrs]))
        print('matched power',lab,'errors',r[0],'se over target scenes',r[1],flush=True)

