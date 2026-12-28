import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=2,suppress=True,linewidth=160)

def probe(ims,label):
    levels=[[],[],[]]
    allq=[]; coords=[]; maps=[]; planes=[]; hist=[]
    for i,im in enumerate(ims):
        c=R.to_t(im)*255
        _,h,w=c.shape
        x=torch.linspace(-1,1,w,device=c.device)[None].expand(h,w)
        y=torch.linspace(-1,1,h,device=c.device)[:,None].expand(h,w)
        r=((x*x+y*y)*.5).sqrt()
        m=c.max(0).values
        qs=m.new_tensor([.5,.95,.999,1.])
        q=torch.stack([torch.quantile(m[(r >= j/10)&(r < (j+1)/10)],qs) for j in range(10)])
        allq.append(q.cpu().numpy())
        loc=torch.where(m==m.max())
        coords.append([round(r[loc].median().item(),2),int(m.max())])
        maps.append(F.adaptive_max_pool2d(m[None],(7,7))[0].cpu().numpy())
        # infer a signal-independent spatial gain from smooth bright, neutral plateaus
        pad=F.pad(c[None],(3,3,3,3),mode='reflect')
        hi=F.max_pool2d(pad,7,1)[0];lo=-F.max_pool2d(-pad,7,1)[0]
        flat=(hi-lo<4) & (c>145)
        for j in range(3):
            mask=flat[j]
            if mask.sum()>0:
                vals=c[j,mask]
                coords1=torch.stack([x[mask],y[mask],vals],1)[::max(1,len(vals)//2000)].cpu().numpy()
                levels[j].append(coords1)
        # inspect images for fixed spatial frequencies at lower amplitude (FFT of spatial highpass)
        hist.append(torch.bincount(c.round().to(torch.long).flatten(),minlength=256).cpu().numpy())
    a=np.array(allq)
    print(label,'mean quantiles',a.mean(0),'maxima',a[:,:,3].max(0),'brightest locations',coords)
    print(label,'envelope over images',np.max(maps,0),'mean',np.mean(maps,0))
    print(label,'individual radial maxima',a[:,:,3])
    for j,cs in enumerate(levels):
        if cs:
            v=np.concatenate(cs);r=np.sqrt((v[:,:2]**2).mean(1));print('flat bright envelope',j,[np.percentile(v[(r>=k/10)&(r<(k+1)/10),2],99.99) if ((r>=k/10)&(r<(k+1)/10)).any() else -1 for k in range(10)])
    print('hist',np.sum(hist,0)[::4])
probe(R.targets(),'source')
probe([R.bicubic(h) for h in R.fit_hr(30)],'generic')
