import numpy as np,torch,resolve as R
import torch.nn.functional as F
def stats(img):
    c=R.to_t(img)[None]
    p=F.unfold(c,64,stride=32)[0].T.reshape(-1,3,64,64)
    win=torch.hann_window(64,device='cuda');win=win[None,:]*win[:,None]
    z=torch.fft.fft2((p-p.mean((2,3),keepdim=True))*win)
    cross=(z*z[:,[1,2,0]].conj()).mean(0)
    power=cross.real.mean(0)
    f=torch.fft.fftfreq(64,device='cuda'); y,x=torch.meshgrid(f,f,indexing='ij')
    r=(x*x+y*y).sqrt(); theta=(torch.atan2(y,x)/torch.pi)%1
    curves=[]
    for k in range(8):
        sector=((theta-k/8+.5)%1-.5).abs()<1/16
        vs=[power[sector&(r>=lo)&(r<hi)].mean().clamp_min(1e-12) for lo,hi in [(0.08,.17),(.2,.28),(.30,.38),(.39,.47)]]
        v=torch.stack(vs); curves.append((v/v[0]).log10()*10)
    lag=[]
    for axis in [x,y]:
        for val in [.18,.34]:
            other=y if axis is x else x
            pick=(axis>val-.04)&(axis<val+.04)&(other.abs()<.08)
            lag.append((cross[:,pick].sum(1).angle()/(2*torch.pi*val)).cpu().numpy())
    patches=p.mean(1)
    # Signed HF coherence between chroma channels for separately oriented wedges
    return torch.stack(curves).cpu().numpy(),np.array(lag)
for label,imgs in [('target',R.targets()),('bicubic',[R.bicubic(x) for x in R.fit_hr(30)])]:
    a,b=zip(*(stats(x) for x in imgs))
    a=np.array(a);print(label,'angular normalized spectra',np.round(np.median(a,0),2))
    print('individual asymmetries diag-anti crosspower',np.round(a[:,2,-1]-a[:,6,-1],2))
    print('RG GB BR shifts (x low/high y low/high)',np.round(np.median(b,0),3))

