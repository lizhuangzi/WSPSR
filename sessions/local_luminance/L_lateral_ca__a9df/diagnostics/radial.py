import torch, resolve as R, numpy as np
import torch.nn.functional as F
np.set_printoptions(precision=2,linewidth=180,suppress=True)
for k,ims in [('t',R.targets()),('b',[R.bicubic(h) for h in R.fit_hr(25)])]:
    rows=[];spec=[];normspec=[]
    for i,a in enumerate(ims):
        x=R.to_t(a)*255;h,w=x.shape[1:]
        y=torch.linspace(-1,1,h,device='cuda')[:,None];z=torch.linspace(-1,1,w,device='cuda')[None,:]
        rad=y*y+z*z
        def stats(mask):
            v=x[:,mask]
            return [float(v.max()),float(torch.quantile(v.flatten(),.999)),float(v.mean())]
        row=np.array([stats((rad>=r)&(rad<r+.2)) for r in np.arange(0,1.99,.2)])
        rows.append(row)
        # high-frequency ratio for green at different radial positions
        p=32;pat=x[1].unfold(0,p,p).unfold(1,p,p).flatten(0,1)
        rr=rad.unfold(0,p,p).unfold(1,p,p).flatten(0,1).mean((-1,-2))
        win=torch.hann_window(p,device='cuda');pat=(pat-pat.mean((-1,-2),keepdim=True))*win*win[:,None]
        f=torch.fft.fft2(pat).abs().square()
        u=torch.fft.fftfreq(p,device='cuda');q=(u[:,None]**2+u**2).sqrt()
        band=lambda l,r:f[:,(q>=l)&(q<r)].mean(1)
        rat=(band(.37,.51)+.1)/(band(.1,.24)+.1)
        spec.append([float(rat[(rr>=r)&(rr<r+.35)].log10().median()) for r in np.arange(0,1.74,.35)])
        if k=='t':
            print(i,'max',row[:,0],'.999',row[:,1])
    print(k,'envelope',np.max(rows,axis=0).T,'mean',np.mean(rows,axis=0).T,'spectrum by radius',np.nanmedian(spec,axis=0))

