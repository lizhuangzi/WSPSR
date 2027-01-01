import cv2
import numpy as np
import torch
import resolve as R

np.set_printoptions(precision=3,linewidth=180,suppress=True)
cv2.setNumThreads(1)

def metrics(im):
    x=R.to_t(im)*255
    y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
    r=[]
    for a0 in [y,y.T]:
        for a in [a0,a0.flip((1,))]:
            # Compare adjacent differences with nearby differences of the same JPEG phase.
            d=(a[:,1:]-a[:,:-1]).abs()
            features=[]
            for phase in range(5):
                e=d[:,phase]
                ref=d[:,phase+8:phase+40:8].mean(1)
                features.append(torch.log((e.mean()+1)/(ref.mean()+1)).item())
            # Explicit boundary mirror or replicate signatures survive strongest in texture.
            local=d[:,8:32].mean(1)
            mask=local>local.median()
            features.append(torch.log((d[mask,0].mean()+1)/(d[mask,1:4].mean()+1)).item())
            r.extend(features)
    return np.array(r)

def sim(h,offset):
    h=cv2.GaussianBlur(h,(0,0),sigmaX=.60,sigmaY=1.4)
    x=torch.tensor(h,device='cuda').float()
    for axis in (0,1):
        n=x.shape[axis]
        ii=torch.arange(-10,13,device='cuda')
        d=((ii-1.5-offset)/4).abs()
        wt=torch.where(d<=1,1.5*d**3-2.5*d**2+1,torch.where(d<=2,-.5*d**3+2.5*d**2-4*d+2,0))/4
        idx=(4*torch.arange(n//4,device='cuda')[:,None]+ii)%(2*n)
        idx=torch.minimum(idx,2*n-1-idx)
        x=(x.movedim(axis,0)[idx]*wt.view(1,-1,1,1)).sum(1).movedim(0,axis)
    torch.manual_seed(714)
    x+=7*torch.randn_like(x)
    lr=x.round().clamp(0,255).byte().cpu().numpy()
    _,data=cv2.imencode('.jpg',lr[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,61])
    return cv2.imdecode(data,1)[:,:,::-1]

t=np.array([metrics(im) for im in R.targets()])
print('target',t.mean(0).reshape(4,-1),'SE',(t.std(0)/np.sqrt(len(t))).reshape(4,-1),flush=True)
hs=[np.ascontiguousarray(i[:i.shape[0]//8*8,:i.shape[1]//8*8]) for i in R.fit_hr(40)]
for off in (-1.5,0,1.5):
    m=np.array([metrics(sim(h,off)) for h in hs])
    z=(m.mean(0)-t.mean(0))/np.sqrt(m.var(0,ddof=1)/len(m)+t.var(0,ddof=1)/len(t))
    print('offset',off,'mean',m.mean(0).reshape(4,-1),'z',z.reshape(4,-1),flush=True)
