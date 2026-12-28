import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=2,suppress=True,linewidth=160)
def spectra(imgs):
    N=96
    w=torch.hann_window(N,device='cuda')
    t=torch.fft.fftfreq(N,device='cuda')
    fy,fx=torch.meshgrid(t,t,indexing='ij')
    rr=(fx*fx+fy*fy).sqrt()
    angle=torch.atan2(fy,fx).rad2deg()%180
    out=[]
    for a in imgs:
        c=R.to_t(a)
        y=(c*c.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
        p=y.unfold(0,N,48).unfold(1,N,48).reshape(-1,N,N)
        power=torch.fft.fft2((p-p.mean((1,2),keepdim=True))*w[:,None]*w).abs().square()
        power=power/(power[:,(rr>.06)&(rr<.12)].mean(1)[:,None,None]+1.e-5)
        bins=[]
        for theta in range(0,180,15):
            mask=(((angle-theta+90)%180)-90).abs()<7.5
            bands=torch.stack([power[:,mask&(rr>=lo)&(rr<lo+.04)].mean(1) for lo in np.arange(.04,.50,.04)],1)
            bins.append(torch.log10(bands.mean(0)+1.e-10).cpu().numpy())
        out.append(bins)
    return np.array(out)
t=R.targets()
hrs=R.fit_hr(35)
b=[R.bicubic(a) for a in hrs]
print('sizes hr',[a.shape[:2] for a in hrs])
A=spectra(t)
B=spectra(b)
print('spectral difference (base-10 power) rows 0:15:165 degrees, cols .04-.08 etc')
print(np.median(A,0)-np.median(B,0))
print('target alone')
print(np.median(A,0))
print('directional high end per image')
print(np.round(A[:,::3,10]-A[:,::3,1],2))
for lab,imgs in [('target',t),('bicubic',b)]:
    p=[]
    for a in imgs:
        c=R.to_t(a)*255
        dx=c[:,:,1:]-c[:,:,:-1]
        dy=c[:,1:]-c[:,:-1]
        p.append([[(d[...,i::8].abs().mean()/d.abs().mean()).item() for i in range(8)] for d in (dx,dy.transpose(1,2))])
    print(lab,'phase8',np.mean(p,0))
np.savez('work/spectra.npz',A=A,B=B)

