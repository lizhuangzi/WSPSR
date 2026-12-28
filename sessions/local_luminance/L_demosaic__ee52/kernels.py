import numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(suppress=True,precision=3,linewidth=180)
def mosaic(x):
    c,h,w=x.shape
    m=torch.zeros_like(x)
    m[0,::2,::2]=1;m[1,::2,1::2]=1;m[1,1::2,::2]=1;m[2,1::2,1::2]=1
    k=x.new_tensor([[[1,2,1],[2,4,2],[1,2,1]],[[0,1,0],[1,4,1],[0,1,0]],[[1,2,1],[2,4,2],[1,2,1]]])[:,None]/4
    return F.conv2d(F.pad((x*m)[None],(1,1,1,1),'reflect'),k,groups=3)[0]
def stats(a):
    x=R.to_t(a)*255
    # per-row native green samples, step-normalized peak response along coherent near-vertical edges
    gs=[]
    for g in [x[1],x[1].T]:
        for i in range(2):
            v=g[i::2,1-i::2]
            d=(v[:,1:]-v[:,:-1])
            large=F.avg_pool2d(d[None,None],(5,1),stride=1)[0,0]
            q=large[:,3:-3].abs(); r=d[2:-2,3:-3].abs()
            total=(v[2:-2,7:]-v[2:-2,:-7]).abs()
            local=(r>=d[2:-2,2:-4].abs()) & (r>=d[2:-2,4:-2].abs()) & (q>0.85*r) & (total>40) & (r<1.1*total) & (r>20)
            gs.append((r/(total+0.001))[local])
    ratios=torch.cat(gs)
    edge=torch.quantile(ratios,torch.tensor([.25,.5,.75,.9],device='cuda')) if len(ratios)>10 else x.new_zeros(4)
    # high-frequency noise in flat patches; values in DN
    v=x[0,::2,::2]; m=F.avg_pool2d(v[None,None],8,8)
    std=(F.avg_pool2d(v[None,None].square(),8,8)-m.square()).clamp_min(0).sqrt(); std=std[(m>5)&(m<249)]
    return np.r_[edge.tolist(),torch.quantile(std,torch.tensor([.01,.05,.2],device='cuda')).tolist()]
def report(group,imgs):
    p=R.profile(imgs); sel=list(p)[:8]+list(p)[9:15]
    print(group, 'profile',np.round([p[k].mean() for k in sel],3), 'edge/flat',np.median([stats(a) for a in imgs],0),flush=True)
report('target',R.targets())
hrs=R.fit_hr(30); ids=[i for i in range(30) if i%5!=4]
for group in ['cubic','area','linear','gauss1','gauss2','gauss3','gauss4']:
    imgs=[]
    for i in ids:
        hr=hrs[i]; x=R.to_t(hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8])[None]*255
        if group.startswith('gauss'):
            s=float(group[-1]);k=torch.arange(-12,13,device='cuda')/s;k=(-k.square()/2).exp();k=k/k.sum()
            x=F.conv2d(F.pad(x,(12,12,0,0),'reflect'),k.view(1,1,1,-1).expand(3,-1,-1,-1),groups=3)
            x=F.conv2d(F.pad(x,(0,0,12,12),'reflect'),k.view(1,1,-1,1).expand(3,-1,-1,-1),groups=3)
        mode={'area':'area','cubic':'bicubic'}.get(group,'bilinear')
        kw={} if mode=='area' else dict(align_corners=False,antialias=(group=='cubic'))
        y=F.interpolate(x,scale_factor=.25,mode=mode,**kw)[0]
        imgs.append(R.to_img(mosaic(y.clamp(0,255))/255))
    report(group,imgs)

