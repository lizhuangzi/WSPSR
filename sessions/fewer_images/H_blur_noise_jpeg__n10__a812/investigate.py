import cv2
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

np.set_printoptions(precision=3,suppress=True,linewidth=160)
cv2.setNumThreads(1)
t=R.targets()
h=[np.ascontiguousarray(i[:i.shape[0]//8*8,:i.shape[1]//8*8]) for i in R.fit_hr(40)]
model=[degrade(i) for i in h]
orig=[R.bicubic(i) for i in h]
for label,g in [('target',t),('model',model),('bicubic',orig)]:
    print(label,flush=True)
    profiles=R.profile(g)
    for k,v in profiles.items():
        print(k,round(v.mean(),3),round(v.std(ddof=1)/np.sqrt(len(v)),3))
    rows=[]
    hist=[]
    orient=[]
    floors=[]
    for im in g:
        x=R.to_t(im)*255
        y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
        dy=y[1:]-y[:-1]
        dx=y[:,1:]-y[:,:-1]
        blocks=y.unfold(0,8,8).unfold(1,8,8)
        std=blocks.flatten(2).std(2)
        mean=blocks.mean((2,3))
        # Use smooth local regions to estimate a noise floor in the DCT domain.
        flat=[float((std<s).float().mean()) for s in (0.5,1,2,4)]
        # Edge acutance relative to contrast 4 pixels across the same edge.
        edge=[]
        for a in (y,y.T):
            jump=a[:,4:]-a[:,:-4]
            d=a[:,2:-2]-a[:,1:-3]
            mask=(jump.abs()>40)&(a[:,2:-2]>15)&(a[:,2:-2]<240)
            edge.append(torch.quantile((d/jump)[mask],.97).item())
        row=flat+edge+[y.mean().item(),y.std().item(),*torch.quantile(y.flatten(),torch.tensor([.05,.5,.95],device='cuda')).tolist()]
        # Normalize each angular sector to itself at mid frequencies to
        # reduce the influence of the orientations present in a given scene.
        patch=y.unfold(0,64,32).unfold(1,64,32).reshape(-1,64,64)
        win=torch.hann_window(64,device='cuda')
        spec=torch.fft.fft2((patch-patch.mean((1,2),keepdim=True))*win[:,None]*win).abs().square()
        f=torch.fft.fftfreq(64,device='cuda')
        fy,fx=torch.meshgrid(f,f,indexing='ij')
        r=(fx.square()+fy.square()).sqrt()
        ang=torch.atan2(fy,fx)
        vec=[]
        for theta in (0,np.pi/4,np.pi/2,3*np.pi/4):
            sect=(ang-theta).cos().abs()>np.cos(np.pi/8)
            power=torch.stack([spec[:,sect&(r>=lo)&(r<hi)].mean(1) for lo,hi in ((.08,.16),(.16,.25),(.25,.34),(.34,.44),(.44,.5))],1)
            vec.extend(torch.log10((power[:,1:]+1)/(power[:,:1]+1)).median(0).values.tolist())
        orient.append(vec)
        flatness=[]
        for lo,hi in ((10,55),(55,150),(150,245)):
            subset=std[(mean>lo)&(mean<hi)]
            flatness.extend(torch.quantile(subset,torch.tensor([.02,.1],device='cuda')).tolist() if len(subset) else [np.nan]*2)
        floors.append(flatness)
        rows.append(row)
        hist.append(torch.histc(y,bins=32,min=0,max=256).cpu().numpy()/y.numel())
    print('features mean',np.mean(rows,0),'SE',np.std(rows,0)/np.sqrt(len(g)))
    if label=='target':
        print(np.array(rows))
    print('hist',np.mean(hist,0))
    print('orient',np.mean(orient,axis=0).reshape(4,4),'SE',np.std(orient,axis=0).reshape(4,4)/np.sqrt(len(g)))
    print('flat across intensities',np.nanmedian(floors,axis=0),np.array(floors)[:10])
thumbs=[]
for im in t+model[:10]:
    thumb=cv2.resize(im,(192,128),interpolation=cv2.INTER_AREA)
    thumbs.append(thumb)
cv2.imwrite('montage.jpg',np.vstack([np.hstack(thumbs[k:k+5]) for k in range(0,20,5)])[:,:,::-1])
