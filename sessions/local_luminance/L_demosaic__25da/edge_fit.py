import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from optics import down
from degrade import degrade
dev="cuda"
np.set_printoptions(precision=3,suppress=True,linewidth=140)

def fit(a):
    u=R.to_t(a)[1][None,None]*255
    sm=F.avg_pool2d(F.pad(u,(1,1,1,1),mode='reflect'),3,1)[0,0]
    gx=(sm.roll(-1,1)-sm.roll(1,1))*.5;gy=(sm.roll(-1,0)-sm.roll(1,0))*.5
    strength=(gx**2+gy**2).sqrt()
    pk=F.max_pool2d(strength[None,None],5,1,2)[0,0]
    qual=(strength==pk)&(strength>8)
    qual[:8]=False;qual[-8:]=False;qual[:,:8]=False;qual[:,-8:]=False
    y,x=torch.where(qual)
    if len(x)==0:return np.empty((0,5))
    dy,dx=torch.meshgrid(torch.arange(-5,6,device=dev),torch.arange(-5,6,device=dev),indexing='ij')
    xx=x[:,None]+dx.flatten(); yy=y[:,None]+dy.flatten()
    # Limit support to a disk to avoid orientation bias.
    mask=(((xx+yy)%2==1)&((dx**2+dy**2).flatten()<=27)).float()
    v=u[0,0,yy,xx];dx=dx.flatten().float();dy=dy.flatten().float()
    ang=torch.atan2(gy[y,x],gx[y,x]);b=torch.zeros_like(ang);s=torch.ones_like(ang)*.75
    def level(v,w):return (v*w).sum(1)/w.sum(1).clamp(min=1)
    dist=ang.cos()[:,None]*dx+ang.sin()[:,None]*dy
    lo=level(v,mask*(dist<-2));hi=level(v,mask*(dist>2)); amp=(hi-lo).clamp(min=10)
    # Gauss-Newton fit to native green sites. Offset and angle in LR coordinates.
    eye=torch.eye(5,device=dev)[None]
    for i in range(14):
        dist=ang.cos()[:,None]*dx+ang.sin()[:,None]*dy
        deriv=-ang.sin()[:,None]*dx+ang.cos()[:,None]*dy
        t=(dist-b[:,None])/s[:,None]
        f=.5*(1+torch.erf(t*.70710678))
        pdf=amp[:,None]*torch.exp(-.5*t**2)*.39894228/s[:,None]
        residual=v-(lo[:,None]+amp[:,None]*f)
        J=torch.stack([torch.ones_like(t),f,pdf*deriv,-pdf,-pdf*t],-1)*mask[:,:,None]
        delta=torch.linalg.solve(J.mT@J+eye*.1,J.mT@(residual*mask)[:,:,None])[:,:,0]
        lo+=delta[:,0].clamp(-16,16);amp=(amp+delta[:,1].clamp(-25,25)).clamp(8,400)
        ang+=delta[:,2].clamp(-.18,.18);b=(b+delta[:,3].clamp(-.4,.4)).clamp(-2.5,2.5)
        s=(s+delta[:,4].clamp(-.22,.22)).clamp(.12,2.7)
    err=level(residual.square(),mask).sqrt()
    return torch.stack([s,amp,err,ang,b],1).cpu().numpy()

def run():
    hrs=[np.ascontiguousarray(a[:a.shape[0]//8*8,:a.shape[1]//8*8]) for a in R.fit_hr(40)]
    for name in ['target','ours','bic','lr0.55','lin:1.5','lin:2.3','area:1.6']:
        ds=R.targets() if name=='target' else [degrade(a) if name=='ours' else down(a,name) for a in hrs]
        rows=[]
        for i,a in enumerate(ds):
            z=fit(a);rows.append(z)
            keep=(z[:,1]>40)&(z[:,2]<(.022*z[:,1]+.45))
            if name=='target' and keep.sum()>0:
                print(i,keep.sum(),np.percentile(z[keep,0],[5,25,50,75]),flush=True)
        z=np.concatenate(rows);keep=(z[:,1]>40)&(z[:,2]<.022*z[:,1]+.45)
        print(name,keep.sum(),np.percentile(z[keep,0],[2,5,10,25,50,75]),
              'narrowest high-quality transitions',flush=True)
        for factor in [.006,.012,.025]:
            keep=(z[:,1]>60)&(z[:,2]<factor*z[:,1]+.4)
            for dir in [0,np.pi/4,np.pi/2,3*np.pi/4]:
                take=keep & (abs(np.sin(z[:,3]-dir))<.38)
                if take.sum():print(factor, round(dir,2),take.sum(),np.percentile(z[take,0],[5,25,50,75]),flush=True)
if __name__=='__main__':run()
