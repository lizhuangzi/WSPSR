"""Check transfer to nearby blur and resampling hypotheses on held-out crops."""
from pathlib import Path
import numpy as np
import torch
import resolve as R
from fit_kernel import filterim, kernel

def stress():
    orig=R.load().to(memory_format=torch.channels_last)
    models=[orig]
    labels=['original']
    for label, p in [('warm','work/deep_edit.pt'),('final','submission/edited.pt')]:
        if label=='warm' and not Path(p).exists():
            continue
        m=R.load().to(memory_format=torch.channels_last)
        m.load_state_dict(torch.load(p, map_location='cpu', weights_only=True))
        models.append(m)
        labels.append(label)
    hrs=R.fit_hr()[38:]
    for sx,sy,ang,kind in [(.85,2.32,78,'cubic'),(1.6,2.55,78,'point'),
                            (1.0,2.15,78,'area'),(1.4,2.58,78,'area')]:
        K=kernel(sx,sy,ang,kind)
        scores=[]
        for h in hrs:
            h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
            for fy,fx in [(.28,.66),(.72,.34)]:
                y=int((h.shape[0]//4-112)*fy)*4
                x=int((h.shape[1]//4-112)*fx)*4
                v=h[y:y+448,x:x+448]
                g=R.to_t(v)
                l=filterim(v,K)[None].contiguous(memory_format=torch.channels_last)
                scores.append([R.psnr_y(m(l)[0],g,32) for m in models])
        avg=np.mean(scores,0)
        print('uncertainty check',kind,sy,sx,labels,avg.round(3),'gain',round(avg[-1]-avg[0],3),flush=True)

if __name__=='__main__':
    stress()

