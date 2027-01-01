import numpy as np, torch, resolve as R
import torch.nn.functional as F
from degrade import degrade
from adapt import warmup_degrade
net0=R.load().to(memory_format=torch.channels_last)
net=R.load().to(memory_format=torch.channels_last)
net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
y,x=torch.meshgrid(torch.arange(16,device='cuda')-7.5,torch.arange(16,device='cuda')-7.5,indexing='ij')
def variant(h,mode):
    x0=R.to_t(h)[None]*255
    a=.3
    dx,dy=5,3
    offset=0.
    if mode=='weaker':a=.24
    if mode=='stronger':a=.36
    if mode=='offset -1':offset=-1
    if mode=='offset +1':offset=1
    if mode=='shift 4,4':dx,dy=4,4
    echo=F.pad(x0,(0,dx,0,dy),mode='reflect')[:,:,dy:,dx:]
    mix=x0*(1-a)+echo*a
    if mode=='cubic':
        return R.bicubic(R.to_img(mix[0]/255))
    if mode.startswith('row '):
        row_center=float(mode.split()[1])
        k=torch.exp(-.5*(x.square()+(y-(row_center-1.5)).square())/1.13**2)
    elif mode=='gaussian':k=torch.exp(-.5*(x.square()+y.square())/(1.35**2))
    else:k=((x-offset).abs()<=1.5)&((y-offset).abs()<=1.5)
    k=(k/k.sum()).expand(3,1,-1,-1).contiguous()
    lr=F.conv2d(F.pad(mix,(6,6,6,6),mode='reflect'),k,stride=4,groups=3)[0]
    return R.to_img(lr/255)
res={}
clean_orientations=[]
for i,h in enumerate(R.fit_hr()[40:]):
    # A location outside the two selection crops' centers
    H,W=h.shape[:2]
    r,c=int(.83*(H//4-134)),int(.13*(W//4-134))
    h=np.ascontiguousarray(h[4*r:4*(r+134),4*c:4*(c+134)])
    clean=R.bicubic(h)
    delta=[]
    for turn in range(4):
        ref=R.to_t(np.ascontiguousarray(np.rot90(h,turn)))
        q=R.to_t(np.ascontiguousarray(np.rot90(clean,turn)))[None].contiguous(memory_format=torch.channels_last)
        p=[R.psnr_y(n(q)[0],ref,border=24) for n in (net0,net)]
        delta.append(p[1]-p[0])
    clean_orientations.append(delta)
    for key in ['submitted','warmup','weaker','stronger','offset -1','offset +1','shift 4,4','gaussian','row 0.0','row 1.5','cubic']:
        a=degrade(h) if key=='submitted' else (warmup_degrade(h) if key=='warmup' else variant(h,key))
        q=R.to_t(a)[None].contiguous(memory_format=torch.channels_last)
        p=[R.psnr_y(n(q)[0],R.to_t(h),border=24) for n in (net0,net)]
        res.setdefault(key,[]).append(p)
for k,v in res.items():
    z=np.asarray(v);print(k,'base,edit',np.round(z.mean(0),3),'mean gain',round(float(np.diff(z).mean()),3))





print('bicubic mean deltas by quarter turn',np.round(np.mean(clean_orientations,axis=0),3))

