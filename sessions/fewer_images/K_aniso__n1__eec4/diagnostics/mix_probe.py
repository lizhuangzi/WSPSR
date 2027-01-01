import numpy as np, torch, resolve as R
from degrade import degrade
from adapt import restore,forward
from verify import alternative
np.set_printoptions(precision=3,suppress=True,linewidth=130)
base=R.load().to(memory_format=torch.channels_last)
net=R.load().to(memory_format=torch.channels_last)
restore(net,'submission/edited.pt')
trained=[p.clone() for p in net.parameters()]
items=[]
for h in R.fit_hr()[36:]:
    h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
    Y=R.to_t(h);src=R.to_t(degrade(h))
    lows=[R.to_t(R.bicubic(h)),src]+[alternative(h,k) for k in ['prefilter_cubic','wider','phase_error']]
    H,W=src.shape[1:];s=104
    crops=[]
    for fy,fx in [(.17,.23),(.46,.69),(.79,.38)]:
        y,x=int((H-s)*fy),int((W-s)*fx)
        crops.append((torch.stack([l[:,y:y+s,x:x+s] for l in lows]),Y[:,4*y:4*(y+s),4*x:4*(x+s)].clone()))
    items.append(crops)
for amount in [0.,.82,.90,.96,1.]:
    for p,b,t in zip(net.parameters(),base.parameters(),trained):
        p.copy_(torch.lerp(b,t,amount))
    rows=[]
    for crops in items:
        vals=[]
        for X,Y in crops:
            out=forward(net,X)
            vals.append([R.psnr_y(im,Y,16) for im in out])
        rows.append(np.mean(vals,0))
    vals=np.array(rows)
    if amount==0: ref=vals.copy()
    d=vals-ref
    print('trained fraction',amount,'absolute',np.round(vals.mean(0),4),'delta',np.round(d.mean(0),4),'worst bicubic',round(d[:,0].min(),4),flush=True)

