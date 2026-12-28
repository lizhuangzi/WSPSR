import torch, numpy as np, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def analyze(a):
    x=R.to_t(a)*255
    # vertical/horizontal profile through native green. Use achromatic detail from all native colors with DC channel offsets corrected.
    vals=[]
    for v in [x,x.transpose(1,2)]:
        c,h,w=v.shape
        raw=v[1].clone();raw[::2,::2]=v[0,::2,::2];raw[1::2,1::2]=v[2,1::2,1::2]
        # Green profiles along one row, native samples spaced 2 LR. Stack nearly axis-aligned edges in 6 consecutive rows to interlace the two phases.
        g=v[1]; sm=F.avg_pool2d(g[None,None],(7,1),1)[0,0]
        d=sm[:,1:]-sm[:,:-1]
        mask=(d[:,5:-5].abs()>15)&(d[:,5:-5].abs()>=d[:,4:-6].abs())&(d[:,5:-5].abs()>d[:,6:-4].abs())
        yy,xx=mask.nonzero(as_tuple=True); xx=xx+5
        if not len(xx):continue
        # interlace native green by averaging over 3 rows each at each sample site; tiny slants only
        of=torch.arange(-4,6,device='cuda')
        col=xx[:,None]+of; row=yy[:,None]+1+(1-(yy[:,None]+1+col)%2)
        line=(g[row,col]+g[row+2,col]+g[row+4,col])/3
        side1=line[:,:3].mean(1);side2=line[:,-3:].mean(1);amp=(side2-side1)
        center=(line-side1[:,None])/(amp[:,None]+1e-7)
        jitter=(g[row,col]-g[row+4,col]).abs().amax(1)/(amp.abs()+1e-4)
        ok=(amp.abs()>40)&(center[:,:3].abs().amax(1)<.065)&((center[:,-3:]-1).abs().amax(1)<.065)&(jitter<.1)
        center=center[ok]
        if len(center)==0: continue
        # Gaussian edge least squares, also phase at estimated sharp boundaries.
        sigma=torch.linspace(.25,2,36,device='cuda')
        loc=torch.linspace(-1.4,2.4,77,device='cuda')
        template=.5*(1+torch.erf((of[None,None,:]-loc[None,:,None])/(sigma[:,None,None]*2**.5)))
        T=template.reshape(-1,len(of))
        for v0 in center.split(2048):
            cost=(T*T).sum(1)-2*v0@T.T
            arg=cost.argmin(1)
            vals.append(torch.stack([sigma[arg//len(loc)],loc[arg%len(loc)],((T[arg]-v0)**2).mean(1).sqrt()],1))
    # Flat-patch native-channel residuals. Use highpass checked against eight nearest same-plane samples.
    z=x[0,::2,::2]; mu=F.avg_pool2d(z[None,None],3,1)[0,0];hp=z[1:-1,1:-1]-mu
    sz=6; var=F.avg_pool2d(hp[None,None].square(),sz,sz).flatten().sqrt()
    if vals: v=torch.cat(vals); v=v[v[:,2]<.05]
    else: v=x.new_empty((0,3))
    return v,torch.quantile(var,torch.tensor([.01,.05,.1,.25],device='cuda')).cpu().numpy()
def report(group,imgs):
    out=[analyze(im) for im in imgs];v=torch.cat([p[0] for p in out])
    print(group,'edges',len(v),'sigma percentiles',torch.quantile(v[:,0],v.new_tensor([.05,.10,.25,.5,.75,.9])).tolist(),'phase (cycles=1,2,4)',[[round(y.item(),3) for y in [torch.cos(2*np.pi*n*v[:,1]).mean(),torch.sin(2*np.pi*n*v[:,1]).mean()]] for n in [1,2,4]],'flat floor',np.median([z[1] for z in out],0),flush=True)
    if group=='target':
        for i,(vi,si) in enumerate(out):print(i,len(vi),torch.quantile(vi[:,0],vi.new_tensor([.1,.5])).tolist() if len(vi) else [],si)
report('target',R.targets())
hrs=R.fit_hr(28)
for s in [1.5,2.,2.5,3.]:
    imgs=[]
    for i,hr in enumerate(hrs):
        if i%5==4: continue
        x=R.to_t(hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8])[None]
        k=torch.arange(-12,13,device='cuda')/s;k=(-k.square()/2).exp();k=k/k.sum()
        x=F.conv2d(F.pad(x,(12,12,0,0),'reflect'),k.view(1,1,1,-1).expand(3,-1,-1,-1),groups=3)
        x=F.conv2d(F.pad(x,(0,0,12,12),'reflect'),k.view(1,1,-1,1).expand(3,-1,-1,-1),groups=3)
        y=F.interpolate(x,scale_factor=.25,mode='bilinear',align_corners=False)[0]
        imgs.append(R.to_img(y))
    report(str(s),imgs)

