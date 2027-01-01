import torch, numpy as np, resolve as R
import torch.nn.functional as F
ts=R.targets()
hs=R.fit_hr(36)
bs=[R.bicubic(h) for h in hs]
def frequency(img):
    x=R.to_t(img)
    y=(x*x.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
    p=y.unfold(0,64,32).unfold(1,64,32).reshape(-1,64,64)
    win=torch.hann_window(64,device='cuda')
    s=torch.fft.fft2((p-p.mean((1,2),keepdim=True))*win[:,None]*win[None,:]).abs().square()
    f=torch.fft.fftfreq(64,device='cuda')
    fy,fx=torch.meshgrid(f,f,indexing='ij')
    r=(fx**2+fy**2).sqrt()
    angle=torch.atan2(fy,fx)*180/np.pi
    good=(s[:,(r>.04)&(r<.18)].mean(1)>1)
    s=s[good] if good.any() else s
    rows=[]
    for deg in np.arange(0,180,15):
        mask=(torch.remainder(angle-deg+90,180)-90).abs()<8
        rings=[s[:,mask&(r>=lo)&(r<lo+.075)].mean(1).clamp_min(1e-9).log10() for lo in [.055,.15,.25,.35,.42]]
        rows.append(torch.stack([v-rings[0] for v in rings[1:]]).median(1).values)
    return torch.stack(rows).cpu().numpy()
for name,imgs in [('target',ts),('bicubic',bs)]:
    a=np.array([frequency(x) for x in imgs])
    print(name,'relative power (rows angle)',np.round(a.mean(0),3))
    if name=='target':t=a
    else:print('diff',np.round(t.mean(0)-a.mean(0),3))
def vals(img):
    x=R.to_t(img)*255
    # inter-channel edge displacement via difference of normalized directional correlations
    dx=x[:,:,2:]-x[:,:,:-2]
    dy=x[:,2:,:]-x[:,:-2,:]
    def shift(a,b):
        a=a-a.mean()
        b=b-b.mean()
        cross=torch.fft.rfft2(a)*torch.fft.rfft2(b).conj()
        corr=torch.fft.irfft2(cross/(cross.abs()+.000001)**.85,s=a.shape)
        peak=corr.argmax().item()
        v,w=divmod(peak,a.shape[1])
        return [v if v<a.shape[0]/2 else v-a.shape[0],w if w<a.shape[1]/2 else w-a.shape[1],round(float((corr[0,1]-corr[0,-1])/(2*corr[0,0]-corr[0,1]-corr[0,-1]))/2,2),round(float((corr[1,0]-corr[-1,0])/(2*corr[0,0]-corr[1,0]-corr[-1,0]))/2,2)]
    return [shift(dx[0],dx[1]),shift(dx[2],dx[1])],np.round(torch.quantile(x.flatten(1),x.new_tensor([.01,.5,.99]),dim=1).cpu().numpy().T,1)
for img in ts:print('color',vals(img))
