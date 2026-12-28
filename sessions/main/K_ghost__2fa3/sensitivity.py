"""Perturb uncertain optical parameters without refitting the network."""
import sys
sys.path.insert(0,"work")
import numpy as np, torch as T, torch.nn.functional as F, resolve as R
from degrade import degrade

def render(h, cfg):
    ox,oy,sig,mass,dx,dy,gam=cfg
    t=T.arange(-9,10,device="cuda")
    yy,xx=T.meshgrid(t,t,indexing="ij")
    def g(x,y):
        z=T.exp(-((xx-x)**2+(yy-y)**2)/(2*sig**2))
        return z/z.sum()
    k=(1-mass)*g(ox,oy)+mass*g(ox+dx,oy+dy)
    x=R.to_t(h).pow(gam)[:,None]
    out=F.conv2d(F.pad(x,(9,9,9,9),"reflect"),k[None,None],stride=4)
    return R.to_img(out[:,0].clamp_min(0).pow(1/gam))
cfgs={
    'nominal':(-.85,.25,.97,.292,4.57,3.72,1),
    'phase early':(-1.25,-.25,.97,.292,4.57,3.72,1),
    'phase late':(-.45,.75,.97,.292,4.57,3.72,1),
    'narrow':(-.85,.25,.87,.275,4.45,3.45,1),
    'wide':(-.85,.25,1.08,.31,4.65,3.9,1),
    'local power 1.6':(-.85,.25,.97,.292,4.57,3.72,1.6),
}
from pathlib import Path
nets=[R.load()]
labels=["original"]
for label,path in (("first","work/first_edit.pt"),("selected","submission/edited.pt")):
    if label=="first" and not Path(path).exists():
        continue
    net=R.load()
    net.load_state_dict(T.load(path,map_location='cpu',weights_only=True))
    nets.append(net)
    labels.append(label)
imgs=[]
for i,h in enumerate(R.fit_hr()):
    if i not in (38,39,40,41,42,43,46,47,48,49): continue
    ht,wt=h.shape[:2]
    # Arbitrary interior crops with their upper-left on the stride-four grid.
    crops=[]
    for y,x in ((.15,.26),(.63,.58)):
        p=min(640,ht//8*8,wt//8*8)
        y=int(y*(ht-p))//8*8; x=int(x*(wt-p))//8*8
        crops.append(h[y:y+p,x:x+p])
    imgs.append(crops)
for name,cfg in cfgs.items():
    rows=[]
    for crops in imgs:
        ds=[]
        for h in crops:
            lr=R.to_t(render(h,cfg))
            hr=R.to_t(h)
            ds.append([R.psnr_y(net(lr[None])[0],hr,border=16) for net in nets])
        rows.append(-10*np.log10(np.mean(10**(-np.array(ds)/10),0)))
    a=np.mean(rows,0)
    print(name,', '.join(labels),np.round(a,3),'gain',round(a[-1]-a[0],3),flush=True)
R.compare(degrade,n=24)

