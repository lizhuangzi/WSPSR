import numpy as np
import torch
import torch.nn.functional as F
import resolve as R

N=64
def data(img,scale):
    x=R.to_t(img)
    y=(x*x.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
    n=scale*N
    p=y.unfold(0,n,n//2).unfold(1,n,n//2).reshape(-1,n,n)
    win=torch.hann_window(n,device='cuda')
    s=(torch.fft.fft2((p-p.mean((1,2),keepdim=True))*win[:,None]*win[None,:]).abs().square()/scale**4)
    e=s[:,2:9,2:9].mean((1,2))
    s=s[e>=e.quantile(.3)]
    # Typical local spectrum, keeping only the central 70% to suppress isolated lines.
    return torch.log(s.clamp_min(1e-7)).median(0).values.exp()

def avg_spectrum(imgs,scale):
    a=torch.stack([data(im,scale) for im in imgs])
    return a.clamp_min(1e-7).log().mean(0).exp()
hs=R.fit_hr(38)
hs=[v for i,v in enumerate(hs) if i%4!=3]
ts=R.targets()
src=avg_spectrum(ts,1)
bc=avg_spectrum([R.bicubic(h) for h in hs],1)
hr=avg_spectrum(hs,4)
def fold(a):return a.reshape(4,N,4,N).sum((0,2))
def tensors(n,spacing):
    f=torch.fft.fftfreq(n,device='cuda',d=spacing)
    return torch.meshgrid(f,f,indexing='ij')
y,x=tensors(4*N,1)
v,u=tensors(N,1)
r=(v**2+u**2).sqrt()
rr=r.clamp_min(.07)
mask=(r>.065)&(r<.69)
az=torch.atan2(v,u)
rough=(1+2*((v==0)|(u==0))).float()
def transfer(f):
    t=(torch.arange(16,device='cuda')-7.5)
    d=t.abs()/4
    c=torch.where(d<=1,1.5*d**3-2.5*d**2+1,-.5*d**3+2.5*d**2-4*d+2)
    return ((2*np.pi*t*f[:,:,None]).cos()*c).sum(-1)/c.sum()
cub=(transfer(x)*transfer(y))**2
hist=fold(hr*cub)
obs=(src/bc).log10()
# Match 2D spectral shape, allowing modest between-scene differences in
# low-frequency anisotropy and spectral slope. Report frequency-band residuals.
def score(nm):
    t=torch.tensor([.7,2.,1.40,.0,.0,.0,.0,.0,.0],device='cuda',requires_grad=True)
    opt=torch.optim.Adam([t],lr=.025)
    for j in range(410):
        with torch.enable_grad():
            a,b,th,shift,slope,c2,s2,c4,s4=t
            u1=x*th.cos()+y*th.sin()
            v1=-x*th.sin()+y*th.cos()
            k=torch.exp(-4*np.pi**2*((a*v1)**2+(b*u1)**2))
            if nm=='motion':
                k=torch.exp(-4*np.pi**2*(a**2)*(x*x+y*y))*torch.sinc(b*np.sqrt(12)*u1).square()
            if nm=='gauss_no_cubic':
                k=k
            elif nm=='gauss_area':
                area=(torch.cos(np.pi*x)*torch.cos(2*np.pi*x)*torch.cos(np.pi*y)*torch.cos(2*np.pi*y))**2
                k=k*area
            else:
                k=k*cub
            predict=(fold(hr*k)/hist).clamp_min(1e-8).log10()
            nuisance=shift+slope*(rr/.14).log10()+c2*torch.cos(2*az)+s2*torch.sin(2*az)+c4*torch.cos(4*az)+s4*torch.sin(4*az)
            err=obs-predict-nuisance
            # Limit isolated scene-specific Fourier peaks.
            loss=(torch.sqrt(err[mask]**2+.05**2)/rough[mask]).mean()+.6*slope.square()+.13*(c2*c2+s2*s2+c4*c4+s4*s4)
        opt.zero_grad();loss.backward();opt.step()
    print(nm,np.round(t.detach().cpu().numpy(),3),'loss',round(float(loss),4),'rmse',round(float(err[mask].square().mean().sqrt()),3),flush=True)
    for d in [0,45,80,90,135]:
        m=(torch.remainder(az*180/np.pi-d+90,180)-90).abs()<10
        print(d,[round(float(err[m&(r>q)&(r<q+.08)].mean()),2) for q in [.08,.17,.26,.35,.42,.52,.6]])
for nm in ['gauss_plus_cubic','motion','gauss_no_cubic','gauss_area']:score(nm)
