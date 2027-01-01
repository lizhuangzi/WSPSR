import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=1,linewidth=180,suppress=True)
for name,g in [('target',R.targets()),('generic',[R.bicubic(im) for im in R.fit_hr(40)])]:
    vals=[]
    tiles=[]
    for im in g:
        x=F.avg_pool2d(R.to_t(im)*255,4,4)
        y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
        peak=x.amax(0)
        h,w=y.shape
        a,b=torch.meshgrid(torch.linspace(-1,1,h,device='cuda'),torch.linspace(-1,1,w,device='cuda'),indexing='ij')
        rad=a*a+b*b
        row=[]
        for lo,hi in ((0,.13),(.13,.32),(.32,.55),(.55,.8),(.8,1),(1,1.35),(1.35,2.01)):
            m=(rad>=lo)&(rad<hi)
            row.append([y[m].mean().item(),peak[m].max().item(),torch.quantile(peak[m],.999).item()])
        vals.append(row)
        tiles.append(F.adaptive_max_pool2d(peak[None],(7,9))[0].cpu().numpy())
    print(name,'mean lum',np.array(vals)[:,:,0].mean(0),'max',np.max(vals,axis=0)[:,1],
          'per-image maxima',np.array(vals)[:10,:,1], 'normalized shape',np.mean(np.array(vals)[:,:,0]/np.mean(np.array(vals)[:,:,0],axis=1,keepdims=True),0))
    print('envelope',np.max(tiles,axis=0))
