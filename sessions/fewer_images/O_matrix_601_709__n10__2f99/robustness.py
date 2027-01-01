"""Check the selected network on neighboring forward operators using matched held-out crops."""
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from adapt import OUT


def make_lr(hr, kind):
    rgb=R.to_t(hr)[:,None]
    if kind in ("blur then area","blur then cubic"):
        axis=torch.arange(-9,10,device="cuda")
        pad=9
        minor,major,angle=(.97,2.23,77.5) if kind=="blur then area" else (.65,2.12,80.)
        stride=1
    else:
        minor,major,angle,offset={
            "weaker":(1.39,2.34,72.,1.5),
            "stronger":(1.63,2.73,81.,1.5),
            "half HR pixel earlier":(1.51,2.54,76.,1.0),
        }[kind]
        axis=torch.arange(-12,16,device="cuda")-offset
        pad=12
        stride=4
    y,x=torch.meshgrid(axis,axis,indexing="ij")
    a=np.deg2rad(angle)
    k=torch.exp(-.5*(((x*np.cos(a)+y*np.sin(a))/major)**2+
                      ((-x*np.sin(a)+y*np.cos(a))/minor)**2))
    z=F.conv2d(F.pad(rgb,(pad,)*4,mode="reflect"),(k/k.sum())[None,None],stride=stride)
    if kind=="blur then area":
        z=F.avg_pool2d(z,4)
    elif kind=="blur then cubic":
        z=F.interpolate(z,scale_factor=.25,mode="bicubic",align_corners=False,antialias=True)
    return R.to_img(z[:,0])


def main():
    base=R.load().to(memory_format=torch.channels_last)
    net=R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(OUT,map_location="cpu",weights_only=True))
    kinds=["blur then cubic","blur then area","weaker","stronger","half HR pixel earlier"]
    gains={k:[] for k in kinds}
    for i,high in enumerate(R.fit_hr()):
        if i%4!=3:
            continue
        h,w=high.shape[:2]
        high=high[:h//8*8,:w//8*8]
        y=R.to_t(high)
        for k in kinds:
            x=R.to_t(make_lr(high,k))
            h,w=x.shape[1:]
            p=min(112,h,w)
            loc=[(int(a*(h-p)),int(b*(w-p))) for a,b in [(0.2,.25),(.5,.75),(.8,.4)]]
            inp=torch.stack([x[:,v:v+p,u:u+p] for v,u in loc]).contiguous(memory_format=torch.channels_last)
            scores=[]
            for m in [base,net]:
                with torch.autocast("cuda",dtype=torch.float16):
                    outputs=m(inp).float()
                err=[10**(-R.psnr_y(o,y[:,4*v:4*(v+p),4*u:4*(u+p)],16)/10)
                     for o,(v,u) in zip(outputs,loc)]
                scores.append(-10*np.log10(np.mean(err)))
            gains[k].append(scores[1]-scores[0])
    for k in kinds:
        a=np.array(gains[k])
        print(k,"mean",round(a.mean(),3),"per-image range",np.round([a.min(),a.max()],3))


if __name__=="__main__":
    main()
