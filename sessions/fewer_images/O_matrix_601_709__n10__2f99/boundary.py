import numpy as np, torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

def model(hr,offset,border='reflect'):
    x=R.to_t(hr)[:,None]
    # Four origin choices. Use a rotated sampled Gaussian and reflection or replication.
    axis=torch.arange(-12,13,device='cuda')
    y,u=torch.meshgrid(axis,axis,indexing='ij')
    t=np.deg2rad(77)
    xx=u-offset;yy=y-offset
    k=torch.exp(-.5*(((xx*np.cos(t)+yy*np.sin(t))/2.53)**2 + ((-xx*np.sin(t)+yy*np.cos(t))/1.52)**2))
    return R.to_img(F.conv2d(F.pad(x,(12,)*4,mode=border),(k/k.sum())[None,None],stride=4)[:,0])
def extract(img):
    x=R.to_t(img)
    out=[]
    for z in [x,x.flip([1]),x.transpose(1,2),x.transpose(1,2).flip([1])]:
        z=z[:,:13,4:-4]
        d=z[:,1:]-z[:,:-1]
        # Pool 16 columns and robustly normalize by interior local scale.
        n=d.shape[-1]//16
        energy=d[:,:,:n*16].reshape(3,12,n,16).abs().mean((0,3))
        local=energy[2:10].mean(0)
        stable=local>.005
        if not stable.any():stable=local>=0
        ratio=energy[:,stable]/(local[stable]+.001)
        # Compare the outer line pair to the next four, across the same columns.
        m=ratio.clamp(max=4).mean(1)
        out.append(float(m[0]/m[1:6].mean()))
    return out

ts=R.targets()
print('t',np.array([extract(t) for t in ts]).round(2))
hs=[im for i,im in enumerate(R.fit_hr()) if i%4!=3]
def summary(ims):
    z=np.array([extract(im) for im in ims])
    z=z[np.all(np.isfinite(z) & (z>.15) & (z<3),axis=1)]
    print('count',len(z),'abs',z.mean(0).round(3),'median',np.median(z,axis=0).round(3),'asymmetry top/bottom, left/right',np.round((np.log(z[:,::2])-np.log(z[:,1::2])).mean(0),3),'se', ((np.log(z[:,::2])-np.log(z[:,1::2])).std(0)/len(z)**.5).round(3))
summary(ts)
hs=[im[64:-64,64:-64] for im in hs]
for border in ['reflect','replicate']:
    for offset in [0,1.5,2,3]:
        print(border,offset,end=' ');summary([model(im,offset,border) for im in hs])
print('degrade.py',end=' ');summary([degrade(im[:im.shape[0]//8*8,:im.shape[1]//8*8]) for im in hs])


