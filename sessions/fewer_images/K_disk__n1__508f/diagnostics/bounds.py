import numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,linewidth=200)
def measure(a):
    a=R.to_t(a)*255
    v=[]
    for dy,dx in [(0,1),(1,0),(1,1),(1,-1),(0,2),(2,0)]:
        x=a[:,2:-2,2:-2]
        y=a[:,2+dy:a.shape[1]-2+dy,2+dx:a.shape[2]-2+dx]
        d=torch.special.ndtri(((x-.5)/255).clamp(.00001,.99999))-torch.special.ndtri(((y+.5)/255).clamp(.00001,.99999))
        rev=torch.special.ndtri(((y-.5)/255).clamp(.00001,.99999))-torch.special.ndtri(((x+.5)/255).clamp(.00001,.99999))
        d=torch.maximum(d,rev).flatten()
        vv=(dx**2+dy**2)**.5/d.topk(60).values
        v.append(vv[[0,9,29,59]].cpu().numpy())
    return np.array(v)
a=R.targets()[0];print("bounds target",measure(a),flush=True)
hs=R.fit_hr(10)
for mode,sig in [('gauss',1.6),('gauss',2.),('gauss',2.4),('bi',0),('bi',1.),('bi',1.6),('bilinear',0)]:
    rows=[]
    for h in hs:
        v=R.to_t(h)[None]
        if mode=='gauss':
            co=torch.arange(-9,11,device='cuda')-.5
            k=torch.exp(-.5*(co/sig)**2);k/=k.sum()
            v=F.conv2d(F.pad(v,(8,8,8,8),'reflect'),(k[:,None]*k).expand(3,1,-1,-1),stride=4,groups=3)
        else:
            if sig:
                co=torch.arange(-7,8,device='cuda');k=torch.exp(-.5*(co/sig)**2);k/=k.sum()
                v=F.conv2d(F.pad(v,(7,7,7,7),'reflect'),(k[:,None]*k).expand(3,1,-1,-1),groups=3)
            v=F.interpolate(v,scale_factor=.25,mode='bicubic' if mode=='bi' else mode,align_corners=False,antialias=True)
        rows.append(measure(R.to_img(v[0])))
    print('family',mode,sig,np.quantile(rows,[.15,.5],axis=0).round(3),flush=True)

