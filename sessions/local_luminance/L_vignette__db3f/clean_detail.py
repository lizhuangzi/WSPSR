import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
def main():
    import json
    import adapt as A
    info=json.load(open(A.PROGRESS))
    a=R.load();b=R.load();b.load_state_dict(torch.load(A.CHECKPOINT,map_location='cpu',weights_only=True))
    det=A.Evidence().cuda();det.load_state_dict(torch.load('work/detector3.pt',map_location='cuda',weights_only=True))
    bound=A.Ceiling().cuda();bound.load_state_dict(torch.load('work/ceiling.pt',map_location='cuda',weights_only=True))
    l,inner,m,aux,extra=info['lanes'],info['inner'],info['domain_lane'],info['domain_aux'],info['wide_aux']
    A.install(b,l,inner);A.install_domain(b,m,aux,det);A.install_wide(b,l,inner,m,extra);A.install_support(b,l,m,info['support_slots'],bound)
    x=R.to_t(R.targets()[0])[None]
    ideal=A.cues(b.model[0],det,x,True,bound)[0]
    def check(mod,args,out):
        err=(out[0,[m,l[6],l[7]]]-ideal).abs()
        print('exported support and texture channels mean/max error',err.mean((1,2)).tolist(),err.amax((1,2)).tolist(),flush=True)
    hk=A.blocks(b)[A.DEPTH-1].register_forward_hook(check);b(x);hk.remove()
    for i,h in enumerate(R.fit_hr()[38:]):
        t=R.to_t(h);x=R.to_t(R.bicubic(h))[None]
        w=t.new_tensor([.299,.587,.114])[:,None,None]
        v=(x[0]*w).sum(0)
        ref=(a(x)[0].clamp(0,1)*w).sum(0);edit=(b(x)[0].clamp(0,1)*w).sum(0)
        d=edit-ref
        lp=F.avg_pool2d(d[None,None],16,16)[0,0]
        gt=(t*w).sum(0)
        er=((ref-gt)**2).mean();ee=((edit-gt)**2).mean()
        dr=F.interpolate(lp[None,None],size=d.shape,mode='bilinear',align_corners=False)[0,0]
        hp=10*torch.log10(er/((edit-dr-gt)**2).mean())
        print(38+i,'brightness mean/std',float(v.mean()*255),float(v.std()*255),'near-white',float((x.amax(1)>.978).float().mean()),'chroma',float((x[:,0]-x[:,2]).abs().mean()),'lowpass drift rms in codes',float(lp.square().mean().sqrt()*255),'bicubic delta after oracle low-frequency alignment',float(hp))
main()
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
        print(label,'edge stats L/R/T/B',np.round(s.mean(0),3),'asymmetry and SE',np.round(diff.mean(0),3),np.round(diff.std(0)/len(s)**.5,3))
main()

