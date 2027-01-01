import resolve as R
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from degrade import degrade

torch.set_num_threads(1)
cv2.setNumThreads(1)
np.set_printoptions(suppress=True,precision=3,linewidth=200)
def features(img):
    x=(R.to_t(img)*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)*255
    out=[]
    for y in (x,x.T.contiguous()):
        p=F.avg_pool2d(y[None,None],(5,1),1)[0,0].unfold(1,11,1)
        v=F.avg_pool2d(y[None,None].square(),(5,1),1)[0,0].unfold(1,11,1)-p.square()
        left=p[:,:,:3].mean(-1)
        right=p[:,:,-3:].mean(-1)
        contrast=right-left
        z=(p-left[:,:,None])/(contrast[:,:,None]+1e-5)
        mask=(contrast.abs()>38)&(z[:,:,5]>=.5)&(z[:,:,4]<.5)
        mask&=(z[:,:,:3].abs().amax(-1)<.13)&((z[:,:,-3:]-1).abs().amax(-1)<.13)
        mask&=(v[:,:,3:7].clamp_min(0).mean(-1).sqrt()<.16*contrast.abs())
        z=z[mask]
        if len(z)<1:
            out.append(np.empty((0,6)))
            continue
        # The integral of 4*ESF*(1-ESF) in the rising interval measures width.
        z=z[:,2:-2]
        clipped=z.clamp(0,1)
        d=z[:,1:]-z[:,:-1]
        vec=torch.stack([d.amax(-1), (4*clipped*(1-clipped)).sum(-1),z.amin(-1),z.amax(-1)-1,d[:,2]+.5*(d[:,1]+d[:,3]),contrast[mask].abs()],1)
        out.append(vec.cpu().numpy())
    return out

def summarize(name,imgs):
    r=[features(im) for im in imgs]
    print(name,flush=True)
    for axis in (0,1):
        per=[v[axis] for v in r if len(v[axis])>=10]
        print('axis',axis,'counts',[len(v[axis]) for v in r])
        print('sharp peak .9, sharp width .1, means low/high overshoot, mid peak/width')
        vals=np.array([[np.quantile(x[:,0],.9),np.quantile(x[:,1],.1),x[:,2].mean(),x[:,3].mean(),*np.median(x[:,:2],0)] for x in per])
        print('per scene median',np.median(vals,0),'mean',vals.mean(0),'SE',vals.std(0)/np.sqrt(len(vals)))
        if name=='target':
            print(vals)

def make(g,sx,sy):
    out=[]
    for im in g:
        if sx>0:
            im=cv2.GaussianBlur(im,(0,0),sigmaX=sx,sigmaY=sy)
        lr=R.bicubic(im)
        z=R.to_t(lr)*255
        torch.manual_seed(245)
        z+=7*torch.randn_like(z)
        lr=R.to_img(z/255)
        ok,buf=cv2.imencode('.jpg',lr[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,61])
        out.append(cv2.imdecode(buf,1)[:,:,::-1])
    return out

summarize('target',R.targets())
g=R.fit_hr(40)
for sx,sy in ((0,0),(1,1),(1,2),(1.5,2.5),(2,3)):
    summarize((sx,sy),make(g,sx,sy))
