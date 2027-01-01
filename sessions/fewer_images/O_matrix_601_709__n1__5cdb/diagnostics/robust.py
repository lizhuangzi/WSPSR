"""Stress test the trained state dict under nearby sampling hypotheses."""
import math, torch, numpy as np, torch.nn.functional as F, resolve as R
from adapt import setup
from degrade import degrade

def candidates(hr):
    u=torch.arange(24,device='cuda').float()-11.5
    yy,xx=torch.meshgrid(u,u,indexing='ij')
    def g(x,y,sx,sy,r):
        v=torch.exp(-.5*((x/sx).square()-2*r*x*y/(sx*sy)+(y/sy).square())/(1-r*r))
        return v/v.sum()
    def cubic(x):
        a=x.abs()/4
        return torch.where(a<=1,1.5*a**3-2.5*a**2+1,torch.where(a<2,-.5*a**3+2.5*a**2-4*a+2,0))
    base=cubic(xx)*cubic(yy);base=base/base.sum()
    d=torch.arange(-8,9,device='cuda').float()
    y,x=torch.meshgrid(d,d,indexing='ij')
    gauss=g(xx,yy,1.76,2.61,.19)
    opt=g(x,y,1.03,2.17,.395)
    bic=F.conv2d(base[None,None],opt[None,None],padding=8)[0,0]
    theta=math.radians(76)
    motion=sum(g(x-j*6.9*math.cos(theta),y-j*6.9*math.sin(theta),1.02,1.02,0) for j in torch.linspace(-.5,.5,17,device='cuda'))
    mo=F.conv2d(base[None,None],motion[None,None],padding=8)[0,0]
    kernels=[gauss,bic,mo,g(xx,yy,1.5,2.35,.19),g(xx,yy,1.95,2.85,.19),g(xx+.75,yy+.75,1.76,2.61,.19)]
    t=R.to_t(hr)*255
    k=torch.stack([v/v.sum() for v in kernels])[:,None]
    v=F.conv2d(F.pad(t[:,None],(10,10,10,10),mode='replicate'),k,stride=4)
    return v.permute(1,0,2,3).round().clamp(0,255)/255

def checks():
    setup();net=R.load().to(memory_format=torch.channels_last)
    edited=R.load().to(memory_format=torch.channels_last);edited.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    vals=[]
    for hr in R.fit_hr()[40:]:
        h,w=hr.shape[:2];y,x=h//8*4-224,w//8*4-224
        v=hr[y:y+448,x:x+448]
        inputs=candidates(v).to(memory_format=torch.channels_last)
        scores=[]
        for m in (net,edited):
            scores.append([R.psnr_y(o,R.to_t(v),border=24) for o in m(inputs)])
        vals.append(np.subtract(*scores[::-1]))
    vals=np.array(vals)
    print('Gaussian, cubic composite, motion composite, narrower, wider, offset (-.75,-.75) HR: mean gains',vals.mean(0).round(3),'minimum',vals.min(0).round(3))
    clean_deltas=[]
    for h in R.fit_hr()[40:]:
        hh,ww=h.shape[:2]
        y,x=hh//8*4-224,ww//8*4-224
        v=R.to_t(h[y:y+448,x:x+448])
        # Derived validation views cover smooth material and abrupt palette boundaries.
        vs=[v,(v*7).round()/7, F.avg_pool2d(F.pad(v[None],(2,2,2,2),mode='reflect'),5,1)[0],(v-.5).mul(1.6).add(.5).clamp(0,1)]
        scores=[]
        for view in vs:
            ref=R.to_img(view)
            inp=R.to_t(R.bicubic(ref))[None].to(memory_format=torch.channels_last)
            scores.append(R.psnr_y(edited(inp)[0],R.to_t(ref),24)-R.psnr_y(net(inp)[0],R.to_t(ref),24))
        clean_deltas.append(scores)
    q=np.array(clean_deltas)
    print('bicubic original, palette, smoothed, contrast: mean change',q.mean(0).round(3),'minimum',q.min(0).round(3))
    target=R.targets()[0]
    for name,m in [('original',net),('edited',edited)]:
        s=m(R.to_t(target)[None].to(memory_format=torch.channels_last))[0].clamp(0,1)
        # Flat sky and a patch with structural detail, using matched interior regions.
        for area,view in [('sky',s[:,16:168,16:-16]),('structure',s[:,272:660,804:1220])]:
            y=(view*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
            dx=y[:,1:]-y[:,:-1];dy=y[1:,:]-y[:-1,:]
            print(name,area,'gradient RMS in DN x/y',float(dx.square().mean().sqrt()*255),float(dy.square().mean().sqrt()*255))
if __name__=='__main__':checks()


