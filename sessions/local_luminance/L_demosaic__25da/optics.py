"""Estimate the common pre-CFA transfer using green raw samples and straight edges."""
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from model_probe import mosaic
np.set_printoptions(precision=4,suppress=True,linewidth=160)
dev='cuda'

def filt(x,sig):
    r=int(np.ceil(3.5*sig))
    k=torch.softmax(-.5*(torch.arange(-r,r+1,device=dev)/sig)**2,dim=0)
    return F.conv2d(F.pad(x[None],(r,r,r,r),mode='reflect'),(k[:,None]*k[None,:]).expand(3,1,-1,-1),groups=3)[0]

def down(a,name):
    x=R.to_t(a)
    if name=='bic':y=R.to_t(R.bicubic(a))
    elif name.startswith('lr'):
        y=filt(R.to_t(R.bicubic(a)),float(name[2:]))
    else:
        s=float(name.split(':')[1])
        if s: x=filt(x,s)
        if name.startswith('area'):y=F.avg_pool2d(x,4)
        elif name.startswith('point'):y=x[:,::4,::4]
        else:y=F.interpolate(x[None],scale_factor=.25,mode='bilinear',align_corners=False)[0]
    return R.to_img(mosaic(y))

def metrics(a):
    x=R.to_t(a)*255
    g=x[1];n,m=g.shape
    # Responses on the native green diagonal lattice: no interpolated values here.
    yy,xx=torch.meshgrid(torch.arange(5,n-5,device=dev),torch.arange(5,m-5,device=dev),indexing='ij')
    parity=(yy+xx)%2==1
    yy,xx=yy[parity],xx[parity]
    stats=[]
    for dy,dx in [(1,1),(0,2)]:
        p=g[yy,xx];l=g[yy-dy,xx-dx];r=g[yy+dy,xx+dx]
        ll=g[yy-2*dy,xx-2*dx];rr=g[yy+2*dy,xx+2*dx]
        steps=torch.stack([l-ll,p-l,r-p,rr-r])
        # Ratio of third/first difference energy. Also after stratifying by local contrast.
        d1=(r-p);d3=(rr-3*r+3*p-l)
        stats+=[float(d3.square().mean()/d1.square().mean())]
        # Sharp isolated monotone steps. For sharpest edges choose high percentiles.
        total=rr-ll
        good=(total.abs()>35)&((steps*total.sign()).min(0).values>=-1)
        if good.sum()>16:
            slope=(steps[:,good]*total[good].sign()).max(0).values/total[good].abs()
            stats+=torch.quantile(slope,torch.tensor([.75,.95,.99],device=dev)).tolist()
        else:stats += [np.nan]*3
    # CFA-phase error seen by a same-row color-difference predictor.
    h=x[:,4:-4,4:-4]
    local=(h[:,1:]-h[:,:-1]).square().mean()
    grad=(g[2:,1:-1]-g[:-2,1:-1]).abs()
    # LR border response as compared to interior 2-pixel differences; ratios separately.
    bd=[]
    for z in (g,g.T):
        b=(z[2:]-z[:-2]).abs().mean(1)
        bd.extend([float(b[0]/(b[2:8].mean()+1e-5)),float(b[-1]/(b[-8:-2].mean()+1e-5))])
    return stats+bd

def run():
    hrs=[np.ascontiguousarray(a[:a.shape[0]//8*8,:a.shape[1]//8*8]) for a in R.fit_hr(40)]
    for name in ['target','bic','lin:1.5','lin:1.9','lin:2.1','lin:2.3','area:1.6','area:1.9','lr0.55','lr0.65','point:2.1']:
        arr=R.targets() if name=='target' else [down(a,name) for a in hrs]
        met=np.array([metrics(a) for a in arr])
        print(name,'median',np.nanmedian(met,axis=0).round(3),'mean',np.nanmean(met,axis=0).round(3),flush=True)
if __name__=='__main__':run()
