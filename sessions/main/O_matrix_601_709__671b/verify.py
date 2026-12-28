from pathlib import Path
import numpy as np
import torch
import resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=175)

def forward(net, a):
    return net(R.to_t(a)[None].contiguous(memory_format=torch.channels_last))[0].clamp(0,1)

def evaluate():
    torch.backends.cudnn.allow_tf32=True
    orig=R.load().to(memory_format=torch.channels_last)
    mod=R.load().to(memory_format=torch.channels_last)
    state=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    mod.load_state_dict(state,strict=True)
    assert all(torch.isfinite(x).all() for x in state.values())
    print('verified state dictionary',len(state),'tensors',sum(v.numel() for v in state.values()),flush=True)
    models=[orig,mod]
    rows=[]
    for i,h in enumerate(R.fit_hr()[38:],38):
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        target=R.to_t(h)
        vals=[]
        for a in [degrade(h),R.bicubic(h)]:
            vals.extend(R.psnr_y(forward(net,a),target) for net in models)
        rows.append(vals)
        print('heldout',i,np.round(vals,3),flush=True)
    V=np.array(rows)
    print('full means [source orig/edit, bic orig/edit]',V.mean(0),'deltas',V[:,1::2].mean(0)-V[:,::2].mean(0),flush=True)
    cys=[]
    for i,a in enumerate(R.targets()):
        lr=R.to_t(a)
        vals=[]
        for net in models:
            sr=R.to_img(forward(net,a))
            cycle=R.to_t(degrade(sr))
            # Report signed mean luma drift as well as LR cycle PSNR.
            weights=lr.new_tensor([.299,.587,.114])[:,None,None]
            bias=((cycle-lr)[:,4:-4,4:-4]*weights).sum(0).mean()*255
            vals.extend((R.psnr_y(cycle,lr),float(bias)))
        cys.append(vals)
        print('target',i,np.round(vals,3),flush=True)
    print('cycle means [orig PSNR,bias,edit PSNR,bias]',np.mean(cys,axis=0),flush=True)

if __name__=='__main__':
    evaluate()

