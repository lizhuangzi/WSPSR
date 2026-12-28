import resolve as R, torch, numpy as np
import torch.nn.functional as F
import cv2
def metrics(imgs):
    vv=[]; vv2=[]; shape=[]
    for img in imgs:
        c=R.to_t(img)[None]*255
        # Use single green vs averaged red/blue second-power to suppress independent noise
        p=F.unfold(c,48,stride=32)[0].T.reshape(-1,3,48,48)
        win=torch.hann_window(48,device='cuda'); win=win[:,None]*win[None,:]
        f=torch.fft.fft2((p-p.mean((2,3),keepdim=True))*win)
        v=(f[:,1]*(f[:,0]+f[:,2]).conj()).real*.5
        fr=torch.fft.fftfreq(48,device='cuda'); y,x=torch.meshgrid(fr,fr,indexing='ij'); r=(x*x+y*y).sqrt()
        ms=[(r>=lo)&(r<lo+.05) for lo in np.arange(.05,.66,.05)]
        powers=torch.stack([v[:,m].mean(1) for m in ms],dim=1)
        v=powers.mean(0)
        vv.append((v/v[0]).cpu().numpy())
        # For each edge, subpixel location from profile centroid; average strong locally monotone edges.
        profiles=[]
        for transpose in (False,True):
            a=c.mean(1)[0]
            if transpose:a=a.T
            a=(a[:-2]+a[1:-1]+a[2:])/3
            z=a.unfold(1,11,1)
            d=z[...,1:]-z[...,:-1]
            polarity=torch.sign(d[...,4:5])
            d=d*polarity
            delta=d[...,2:8].sum(-1)
            take=(d[...,4]==d.max(-1).values)&(delta>68)&(d[...,:2].abs().sum(-1)<.14*delta)&(d[...,8:].abs().sum(-1)<.14*delta)&(d[...,2:8].min(-1).values>-.12*delta)
            profiles.append(d[take]/delta[take,None] if False else d[take]/delta[take][:,None])
        s=torch.cat(profiles)
        if len(s)>15:
            vv2.append(s.mean(0).cpu().numpy())
            shape.append(torch.quantile(s[:,4],torch.tensor([.5,.9,.98],device='cuda')).cpu().numpy())
    print('edges',len(vv2),np.round(np.median(vv2,axis=0),3),'peak',np.round(np.median(shape,axis=0),3))
    print('cross dB',np.round(10*np.log10(np.maximum(1e-10,np.median(vv,axis=0))),2),flush=True)
hrs=R.fit_hr(30)
def model(h,kind):
    if kind in (1,2,3):
        x=R.bicubic(cv2.GaussianBlur(h,(0,0),[0,1.3,1.65,2][kind]))
    elif kind==4:x=cv2.resize(cv2.GaussianBlur(h,(0,0),2.35),None,fx=.25,fy=.25,interpolation=cv2.INTER_LINEAR)
    elif kind==5:x=cv2.GaussianBlur(R.bicubic(h),(0,0),.60)
    else:x=R.bicubic(h)
    return np.clip(x+np.random.default_rng(123).normal(0,7,x.shape),0,255).round().astype(np.uint8)
print('target');metrics(R.targets())
for i in range(6):
    print('model',i);metrics([model(h,i) for h in hrs])

