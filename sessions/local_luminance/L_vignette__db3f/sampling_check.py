import torch
import torch.nn.functional as F
import numpy as np
import resolve as R

def boundary(a):
    u=R.to_t(a)
    stats=[]
    for v in [u,u.transpose(1,2)]:
        for z in [v,v.flip([2])]:
            d=(z[:,:,1:]-z[:,:,:-1]).abs().mean(0)
            # Compare on active scanlines to reduce scene and large smooth-border effects.
            den=d[:,2:10].mean(1)
            m=den>1.2/255
            stats.append(float(((d[m,0]+d[m,1]+.002)/(2*den[m]+.002)).clamp(max=4).mean()))
    return stats

def main():
    from degrade import degrade
    t=R.targets()
    xy=[];zs=[]
    for a in t:
        c=R.to_t(a)*255;h,w=c.shape[-2:]
        y,x=torch.meshgrid(torch.arange(h,device='cuda')-(h-1)/2,torch.arange(w,device='cuda')-(w-1)/2,indexing='ij')
        den=w*w+h*h
        r=(x*x+y*y)*4/den
        z=c.amax(0)
        keep=z>255*(1-.2*r-.03*r*r)-1.6
        xy.append(torch.stack([x[keep],y[keep],torch.full_like(x[keep],float(den))],1))
        zs.append(z[keep])
    x,y,den=torch.cat(xy).double().T;z=torch.cat(zs).double()
    for cx,cy in [(0,0),(.5,.5),(-.5,-.5),(.375,.375),(-.375,-.375)]:
        r=4*((x-cx)**2+(y-cy)**2)/den
        p=255*(1-.2*r-.03*r*r)
        e=z-p
        print('center',cx,cy,'max envelope excess by quadrant',np.round([float(e[(sx*x>=0)&(sy*y>=0)].max()) for sx in [-1,1] for sy in [-1,1]],3))
    h=R.fit_hr(30)
    for label,ims in [('source',t),('centered',[degrade(a) for a in h])]:
        s=np.array([boundary(a) for a in ims])
        diff=s[:,[0,2]]-s[:,[1,3]]
        print(label,'edge stats L/R/T/B',np.round(np.nanmean(s,0),3),'asymmetry and SE',np.round(np.nanmean(diff,0),3),np.round(np.nanstd(diff,0)/np.isfinite(diff).sum(0)**.5,3))
main()

