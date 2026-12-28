import resolve as R
import torch, numpy as np, cv2, os
import torch.nn.functional as F

def fingerprint(a):
    x=R.to_t(a)*255
    y=(x*x.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
    b=y.unfold(0,8,8).unfold(1,8,8).reshape(-1,8,8)-128
    n=torch.arange(8,device='cuda')
    d=((2*n[None,:]+1)*n[:,None]*np.pi/16).cos()*.5
    d[0]*=2**-.5
    v=(d@b@d.T).reshape(-1,64)
    ids=[0,1,8,2,9,16,3,10,17,24,4,11,18,25,32,12,19,26,33,40,20,27,34,41,48]
    v=v[:,ids]
    table=torch.tensor([16,11,12,10,12,14,16,14,13,14,24,19,16,17,18,26,24,22,22,24,40,29,37,35,49],device='cuda')
    # Filter small coefficients in order that a large number of zeros cannot masquerade as lattice evidence.
    mask=v.abs()>4
    quality=torch.arange(20,100,device='cuda')[:,None]
    scale=torch.where(quality<50,5000/quality,200-2*quality)
    steps=((table*scale+50)//100).clamp(1,255)
    sc=[]
    for s in steps:
        sim=(v*2*np.pi/s).cos()
        sc.append(((sim*mask).sum(0)/mask.sum(0).clamp_min(1)).mean())
    scores=torch.stack(sc)
    qi=int(scores.argmax())+20
    # individual fitted spacings for low luma frequencies
    periods=torch.arange(2,61,device='cuda')
    cs=torch.stack([(((v*2*np.pi/p).cos()*mask).sum(0)/mask.sum(0).clamp_min(1)) for p in periods])
    print('jpeg',qi,round(float(scores.max()),3),'periods',periods[cs.argmax(0)][:12].tolist(),'coh',np.round(cs.amax(0)[:12].cpu().numpy(),2),flush=True)
    return qi

def pixstats(a):
    x=(R.to_t(a)*255)
    y=(x*x.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
    # Most common grey/near-grey highlights in flat interiors, plus highlight distribution.
    smooth=F.avg_pool2d((y-F.avg_pool2d(y[None,None],3,1,1)[0,0]).abs()[None,None],5,1,2)[0,0]<.35
    neutral=(x.amax(0)-x.amin(0)<12)&smooth
    hi=y[neutral&(y>180)]
    hist=hi.round().long().bincount(minlength=256)
    print('bright',hist.topk(5).indices.tolist(),hist.topk(5).values.tolist(),'qY',torch.quantile(y.flatten(),y.new_tensor([.001,.5,.95,.99,.999])).round().int().tolist(),'qRGB',torch.quantile(x.flatten(1),x.new_tensor([.999]),dim=1).round().int().tolist(),flush=True)

def estimate():
    T=R.targets()
    q=[]
    for a in T:
        q.append(fingerprint(a))
        pixstats(a)
    return int(np.median(q))

if __name__=='__main__':
    print('Q median',estimate())


