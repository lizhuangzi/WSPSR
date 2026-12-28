import torch
import numpy as np
import resolve as R
from degrade import _reduce

def degrade(hr):
    return _reduce(hr,1.35)

def main():
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    R.compare(degrade,20)
    hs=[np.ascontiguousarray(a[:a.shape[0]//8*8,:a.shape[1]//8*8]) for a in R.fit_hr(38)]
    pairs=[(h,degrade(h)) for h in hs]+[(h,R.bicubic(h)) for h in hs[::2]]
    net=R.load()
    print('layout',net.model[1].sub[0].RDB1,flush=True)
    R.finetune(net,pairs,150,lr=7e-5,seed=113)
    R.save(net,'submission/edited.pt')
    print('first adapted weights saved',flush=True)
main()

