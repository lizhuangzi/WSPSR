"""Repeat the edge, spectral, and bounded-HR camera calibration checks."""
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade


def fit_edges(t):
    x=t[1]
    h,w=x.shape
    gx=(x.roll(-1,1)-x.roll(1,1))*.5
    gy=(x.roll(-1,0)-x.roll(1,0))*.5
    amp=gx.square()+gy.square()
    pooled=F.max_pool2d(amp[None,None],5,1,2)[0,0]
    good=(amp==pooled)&(amp>.05**2)
    idx=torch.where(good[6:-6,6:-6])
    y,z=idx[0]+6,idx[1]+6
    if len(z)>2500:
        ids=torch.linspace(0,len(z)-1,2500,device='cuda').long()
        y,z=y[ids],z[ids]
    if len(z)==0:return np.empty((0,7))
    ax=torch.arange(-5,6,device='cuda')
    v,u=torch.meshgrid(ax,ax,indexing='ij')
    v,u=v.flatten()[None],u.flatten()[None]
    patch=x[y[:,None]+v,z[:,None]+u]
    angle=torch.atan2(gy[y,z],gx[y,z])
    a=patch.amin(1);b=(patch.amax(1)-a).clamp_min(.04)
    sig=torch.ones_like(a); offset=torch.zeros_like(a)
    for _ in range(12):
        q=angle[:,None]
        pos=(u*q.cos()+v*q.sin()-offset[:,None])/sig[:,None]
        cdf=.5*(1+torch.erf(pos*.70710678))
        pdf=torch.exp(-.5*pos.square())*.39894228
        pred=a[:,None]+b[:,None]*cdf
        residual=patch-pred
        dp=b[:,None]*pdf/sig[:,None]
        J=torch.stack([torch.ones_like(cdf),cdf,-dp,-dp*pos,dp*(-u*q.sin()+v*q.cos())],2)
        weight=(1+(residual/(.04*b[:,None]+.002)).square()).rsqrt()[:,:,None]
        JT=(J*weight).transpose(1,2)
        step=torch.linalg.solve(JT@J+torch.eye(5,device='cuda')*.0004,JT@residual[:,:,None])[:,:,0]
        a+=step[:,0].clamp(-.1,.1);b=(b+step[:,1].clamp(-.1,.1)).clamp(.035,1.3)
        offset=(offset+step[:,2].clamp(-.45,.45)).clamp(-2.5,2.5)
        sig=(sig+step[:,3].clamp(-.35,.35)).clamp(.15,3.5)
        angle+=step[:,4].clamp(-.15,.15)
    error=residual.square().mean(1).sqrt()/b
    # Keep both saturation and angle as covariates for interpretation.
    sat=(a<.014)|(a+b>.986)
    rad=((y-(h-1)/2)**2+(z-(w-1)/2)**2).sqrt()
    good=(error<.047)&(b>.13)&(sig>.17)&(sig<2.9)&(offset.abs()<2.3)
    return torch.stack((sig,error,angle,b,sat,rad,(angle-torch.atan2(y-(h-1)/2,z-(w-1)/2)).cos().abs()),1)[good].cpu().numpy()

def summary(name,images):
    rows=[fit_edges(R.to_t(a)) for a in images]
    all_edges=np.concatenate(rows,0)
    print(name,'count',len(all_edges))
    for label,arr in [('all',all_edges),('off-axis',all_edges[np.abs(np.sin(2*all_edges[:,2]))>.4]),
                      ('unclipped',all_edges[all_edges[:,4]==0]),('high contrast',all_edges[all_edges[:,3]>.35]),
                      ('radial outer',all_edges[(all_edges[:,5]>160)&(all_edges[:,6]>.85)]),('tangential outer',all_edges[(all_edges[:,5]>160)&(all_edges[:,6]<.4)]),('tight fit',all_edges[all_edges[:,1]<.023])]:
        if len(arr):print(label,len(arr),'PSF sig percentiles',np.percentile(arr[:,0],[1,5,10,25,50,75]).round(3))
    print('per image p10',np.round([np.percentile(row[:,0],10) if len(row)>4 else np.nan for row in rows],2),flush=True)

def curve(t):
    t=t[1]
    n=80
    p=t.unfold(0,n,48).unfold(1,n,48).reshape(-1,n,n)
    win=torch.hann_window(n,device='cuda')
    z=torch.fft.fft2((p-p.mean((-2,-1),keepdim=True))*win[:,None]*win[None,:])
    f=torch.fft.fftfreq(n,device='cuda').abs()
    yy,xx=torch.meshgrid(f,f,indexing='ij')
    a,b=torch.maximum(yy,xx),torch.minimum(yy,xx)
    vals=[]
    for wedge in [b<.33*a,b>.70*a]:
        bands=[]
        for lo,hi in [(.05,.10),(.10,.20),(.20,.30),(.30,.40),(.40,.50)]:
            bands.append(z[:,wedge&(a>=lo)&(a<hi)].abs().square().mean(-1))
        P=torch.stack(bands,1)
        # Quantization-dominated smooth regions are uninformative for this fit.
        keep=P[:,1]>.5
        if keep.sum()<5:keep=P[:,1]>=P[:,1].median()
        log=P[keep].clamp_min(1e-9).log10()
        # Remove each patch's own extrapolated low-frequency power law.
        trend=(log[:,1:2]-log[:,:1])
        ratios=torch.tensor([.25/.15,.35/.15,.45/.15],device='cuda').log2()
        vals.extend((log[:,2:]-log[:,1:2]-trend*ratios).median(0).values.tolist())
    return vals
def features(images):
    return np.array([curve(R.to_t(a)) for a in images])

def patches(L):
    patches=[]
    for a in L:
        x=R.to_t(a)[1:2,None]*255
        q=F.avg_pool2d(x,3,1,padding=1)
        d=(x-q)
        severity=torch.maximum(-(x+1.9*d),x+1.9*d-255)
        s=severity[0,0,8:-8,8:-8]
        mask=(s==F.max_pool2d(s[None,None],11,1,5)[0,0])
        ss=torch.where(mask,s,-1e5)
        ids=ss.flatten().topk(16).indices
        for ind in ids.tolist():
            y,z=ind//s.shape[1]+8,ind%s.shape[1]+8
            patches.append(x[0,0,y-5:y+6,z-5:z+6])
    return torch.stack(patches)
def matrix(kind,sigma):
    n=11
    x=torch.arange(4*n+32,device='cuda')
    u=torch.arange(n,device='cuda')*4+17.5
    k=torch.zeros((n,len(x)),device='cuda')
    def cubic(t):
        t=t.abs()
        return torch.where(t<=1,1.5*t**3-2.5*t**2+1,torch.where(t<2,-.5*t**3+2.5*t**2-4*t+2,0))
    for j in range(-12,13):
        if kind.startswith('pre'):
            v=x[None,:]+j-u[:,None]
            if kind=='pre-area':raw=(v.abs()<2).float()/4
            else:raw=cubic(v/4)/4
            k+=raw*np.exp(-.5*(j/sigma)**2)
        elif kind=='post-float':
            k+=cubic((x[None,:]-u[:,None]-4*j)/4)*np.exp(-.5*(j/sigma)**2)
    return k/k.sum(1,keepdim=True)
def fit(t,kind,sigma):
    A=matrix(kind,sigma)
    # Projected FISTA with an exact spectral step size; x is any bounded HR.
    norm=torch.linalg.matrix_norm(A,ord=2)**4
    hr=t.mean((1,2),keepdim=True).expand(-1,A.shape[1],A.shape[1]).contiguous()
    z=hr
    for i in range(420):
        est=A@z@A.T
        d=est-t
        d=torch.where((t==0)&(d<0)|(t==255)&(d>0),0,d)
        new=(z-(A.T@d@A)/norm).clamp(0,255)
        z=new+(i/(i+3))*(new-hr);hr=new
    d=((A@hr@A.T).clamp(0,255)-t).abs()
    print(kind,sigma,'max abs',round(d.max().item(),3),'patches exceeding 0.55/1.00/2.00',
          [(d.amax((1,2))>v).sum().item() for v in [.55,1,2]],flush=True)


def main():
    torch.backends.cuda.matmul.allow_tf32=False
    target=R.targets()
    generic=[np.ascontiguousarray(a[:a.shape[0]//8*8,:a.shape[1]//8*8]) for a in R.fit_hr(35)]
    synthetic=[degrade(a) for a in generic]
    summary('source green',target)
    summary('modeled green',synthetic[:30])
    summary('ordinary green',[R.bicubic(a) for a in generic[:30]])
    a,b=features(target),features(synthetic)
    z=(b.mean(0)-a.mean(0))/np.sqrt(b.var(0)/len(b)+a.var(0)/len(a))
    print('normalized green spectrum, axial then diagonal z scores',z.round(3))
    selected=patches(target)
    for width in (1.6,1.75,1.8,1.85,1.9,2.0):
        fit(selected,'pre-area',width)
    fit(selected,'post-float',.525)


if __name__=='__main__':
    main()
