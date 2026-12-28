import torch
import torch.nn.functional as F
import numpy as np
import resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=140)
def probe(ims, label):
    pooled=[];xy=[];spectra=[];ext=[]
    for i,im in enumerate(ims):
        c=R.to_t(im)*255
        _,h,w=c.shape
        v=c.amax(0)
        x=torch.linspace(-1,1,w,device=c.device)[None,:].expand_as(v);y=torch.linspace(-1,1,h,device=c.device)[:,None].expand_as(v)
        # maxima over small tiles, retaining their exact locations
        _,ind=F.max_pool2d(v[None],4,4,return_indices=True)
        ix=ind.flatten()
        xy.append(torch.stack([x.ravel()[ix],y.ravel()[ix],v.ravel()[ix],torch.full_like(v.ravel()[ix],w/h)],1))
        N=32
        centers=torch.stack([x,y],0).unfold(1,N,16).unfold(2,N,16)[:,:,:,N//2,N//2]
        rad=centers.square().mean(0).sqrt().reshape(-1)
        py=(c*c.new_tensor([.299,.587,.114])[:,None,None]).sum(0).unfold(0,N,16).unfold(1,N,16).reshape(-1,N,N)
        K=torch.hann_window(N,device=c.device)
        sp=torch.fft.fft2((py-py.mean((1,2),keepdim=True))*K[:,None]*K[None,:]).abs().square()
        fr=torch.fft.fftfreq(N,device=c.device);r=(fr[:,None]**2+fr[None,:]**2)**.5
        bands=torch.stack([sp[:,(r>a)&(r<=b)].mean(1) for a,b in [(0.07,.15),(.15,.25),(.25,.35),(.35,.45),(.45,.55),(.55,.70)]],1)
        smooth=F.avg_pool2d(F.pad(c[None],(2,2,2,2),mode="reflect"),5,1)[0]
        residual=(c-smooth).square().mean(0)
        s=[]
        for a,b in [(0,.3),(.3,.6),(.6,.8),(.8,1)]:
            mask=(rad>=a)&(rad<b)
            med=bands[mask].mean(0)
            s.append((med[1:]/med[0]).log10().cpu().numpy())
        spectra.append(s)
    print(label,'spectral ratios by radius',np.mean(spectra,0))
    X,Y,V,A=torch.cat(xy).T
    def fit(XX,YY):
        # 0.9998 upper quantile regression on small block maxima; report curve and excursions
        feats=torch.stack([torch.ones_like(X),XX,YY,XX.square(),YY.square(),XX*YY],1)
        idn=(V>185)
        vals=V[idn].double();ff=feats[idn].double(); p=vals.new_tensor([255,-30,-30,-1,-1,-1])
        for j in range(100):
            d=vals-(ff@p)
            wgt=torch.where(d>0,.9998,.0002)/d.abs().clamp_min(.02)
            p=torch.linalg.solve(ff.T@(ff*wgt[:,None]),ff.T@(vals*wgt))
        diff=V-feats@p.float()
        print('envelope params',p.cpu().numpy(),'excess',diff.max().item(),(diff>1).sum().item())
    fit(X.square(),Y.square())
    fit(X.square()*A.square()/(1+A.square()),Y.square()/(1+A.square()))
    for shape in [0,1,2]:
        rad2=[(X*X+Y*Y)/2,(X.square()*A.square()+Y.square())/(1+A.square()),(X.square()*A.square()+Y.square())/torch.maximum(A.square(),torch.ones_like(A))][shape]
        print('radial max/quarter quant',shape,[[round(V[(rad2>=a/20)&(rad2<(a+1)/20)].max().item(),1),round(torch.quantile(V[(rad2>=a/20)&(rad2<(a+1)/20)],.999).item(),1)] for a in range(20)])
    # Color gradient at 99.99 quantile in bins allows discrimination of vertical/horizontal/aspect convention.
    for ratio in [(1.1,3),(.4,.85),(.95,1.05)]:
        m=(A>ratio[0])&(A<ratio[1])
        if not m.any():continue
        print(label,ratio,[[int(V[m&(X.abs()>=i/5)&(X.abs()<(i+1)/5+1e-5)&(Y.abs()>=j/5)&(Y.abs()<(j+1)/5+1e-5)].max()) for i in range(5)] for j in range(5)])
probe(R.targets(),'source')
probe([R.bicubic(h) for h in R.fit_hr(32)],'generic')

