from pathlib import Path
import sys
sys.path.insert(0,str(Path('work').resolve()))
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import _project, _clean, degrade
from adapt import SPLIT
def check_sure():
    torch.backends.cudnn.allow_tf32=True
    gen=torch.Generator(device='cuda').manual_seed(458)
    nets=[R.load().to(memory_format=torch.channels_last) for _ in range(2)]
    nets[1].load_state_dict(torch.load("submission/edited.pt",weights_only=True))
    for dataset in ('simulated','real'):
        rows=[]
        ims=R.targets() if dataset=='real' else R.fit_hr()[SPLIT:]
        for a in ims:
            if dataset=='simulated':
                a=a[:a.shape[0]//8*8,:a.shape[1]//8*8]
                source=R.to_t(degrade(a))
                truth=_clean(a)/255
            else:
                source=R.to_t(a)
                truth=None
            scores=[]
            for fy,fx in ((.23,.67),(.71,.31)):
                y=int((source.shape[1]-112)*fy)
                x=int((source.shape[2]-112)*fx)
                z=source[:,y:y+112,x:x+112][None]
                v=torch.randint(2,z.shape,device="cuda",generator=gen)*2.-1.
                inp=torch.cat([z,z+v/255],0).contiguous(memory_format=torch.channels_last)
                m=F.avg_pool2d(z,7,1,padding=3)
                mask=(m>.1)&(m<.9)
                mask[:,:,:8]=False;mask[:,:,-8:]=False
                mask[:,:,:,:8]=False;mask[:,:,:,-8:]=False
                if mask.sum()<200:continue
                row=[]
                for net in nets:
                    with torch.autocast("cuda", dtype=torch.float16):
                        out=net(inp).float()
                    pred=_project(out.clamp(0,1)).clamp(0,1)
                    delta=((pred[1:]-pred[:1])*v*255)[mask].mean()
                    mse=(((pred[:1]-z)*255)[mask]**2).mean()
                    risk=mse - 49 + 98*delta
                    row.extend([float(mse),float(risk)])
                    if truth is not None:
                        err=(pred[:1]-truth[None,:,y:y+112,x:x+112])*255
                        row.append(float(err[mask].square().mean()))
                scores.append(row)
            if scores:rows.append(np.mean(scores,axis=0))
        print('SURE',dataset,'base/edit, residual MSE, estimated clean LR MSE, actual clean LR MSE if available',np.mean(rows,0),flush=True)
check_sure()
