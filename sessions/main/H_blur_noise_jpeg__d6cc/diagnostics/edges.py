import resolve as R
import torch
import numpy as np
import cv2
import torch.nn.functional as F
from pilot_model import degrade
np.set_printoptions(precision=3,linewidth=170,suppress=True)
def edge_stats(im):
    r,g,b=R.to_t(im)
    y=.299*r+.587*g+.114*b
    v=torch.arange(-8,9,device='cuda')
    dy,dx=torch.meshgrid(v,v,indexing='ij')
    # One candidate per nonoverlapping 9x9 cell, restricted to coherent line segments.
    sm=F.avg_pool2d(y[None,None],3,1,1)[0,0]
    gx=(torch.roll(sm,-1,1)-torch.roll(sm,1,1))/2
    gy=(torch.roll(sm,-1,0)-torch.roll(sm,1,0))/2
    score=gx.square()+gy.square()
    g,idx=F.max_pool2d(score[None,None,9:-9,9:-9],9,9,return_indices=True)
    idx=idx.flatten()[g.flatten()>.00015]
    yy=idx//(y.shape[1]-18)+9
    xx=idx%(y.shape[1]-18)+9
    pat=y[yy[:,None,None]+dy,xx[:,None,None]+dx]
    def region(c):return c[yy[:,None,None]+dy,xx[:,None,None]+dx]
    win=torch.exp(-(dy**2+dx**2)/15)
    ax=(region(gx)*win).sum((1,2))
    ay=(region(gy)*win).sum((1,2))
    norm=(ax*ax+ay*ay).sqrt().clamp_min(1e-8)
    co,si=ax/norm,ay/norm
    normal=dx*co[:,None,None]+dy*si[:,None,None]
    tangent=-dx*si[:,None,None]+dy*co[:,None,None]
    def avg(mask):
        return (pat*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
    support=tangent.abs()<5.5
    lo=avg(support&(normal< -3)&(normal> -6.5))
    hi=avg(support&(normal>3)&(normal<6.5))
    amp=(hi-lo).clamp_min(.001)
    data=(pat-lo[:,None,None])/amp[:,None,None]
    # Weighted phase/width least squares to a normal CDF. Reject textured/curved edges.
    w=(support&(normal.abs()<6.5)).float()
    ix=(amp>.10).nonzero().flatten()
    data,normal,w=(q[ix] for q in (data,normal,w))
    best=torch.full((len(ix),),1e6,device='cuda')
    width=best.clone()
    for sigma in [.18,.27,.36,.45,.54,.63,.72,.81,.90,1.,1.15,1.3,1.5,1.75,2.,2.4]:
        for off in np.arange(-1.2,1.21,.2):
            pred=.5+.5*torch.erf((normal-off)/(1.4142*sigma))
            err=((data-pred).square()*w).sum((1,2))/w.sum((1,2))
            width=torch.where(err<best,sigma,width)
            best=torch.minimum(best,err)
    out=[]
    for ori in [co.abs()>.85,si.abs()>.85,(co.abs()<.85)&(si.abs()<.85)]:
        pick=(best<.006)&ori[ix]
        out.append(width[pick].cpu().numpy())
    return out
def jpeg(a):
    return cv2.imdecode(cv2.imencode('.jpg',a[...,::-1],[1,61])[1],1)[...,::-1].copy()
def model(h,variant):
    h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
    if variant=='bic': return degrade(h)
    if variant=='preblur': h=cv2.GaussianBlur(h,(0,0),.6,sigmaY=1.7)
    return jpeg(cv2.resize(h,(h.shape[1]//4,h.shape[0]//4),interpolation=cv2.INTER_AREA if variant=='area' else cv2.INTER_CUBIC))
def run(label,ims):
    out=[edge_stats(im) for im in ims]
    for j in range(3):
        vals=np.concatenate([a[j] for a in out])
        print(label,j,len(vals),np.quantile(vals,[.05,.15,.30,.5,.7,.85]),'per image medians',np.round([np.median(a[j]) if len(a[j]) else 0 for a in out],2))
if __name__=='__main__':
    run('source',R.targets())
    for mode in ['bic','area','unfiltered','preblur']:
        run(mode,[model(h,mode) for h in R.fit_hr(28)])
