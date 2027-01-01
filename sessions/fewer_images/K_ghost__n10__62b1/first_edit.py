import resolve as R, numpy as np, torch
import torch.nn.functional as F
def synth(h):
    a=R.to_t(h)
    v=torch.arange(-7,8,device='cuda')
    y,x=torch.meshgrid(v,v,indexing='ij')
    k1=(-((x+.6)**2+(y-.2)**2)/(2*.95**2)).exp()
    k2=(-((x-4.)**2+(y-4.2)**2)/(2*.65**2)).exp()
    k=.72*k1/k1.sum()+.28*k2/k2.sum()
    z=F.conv2d(F.pad(a[:,None],[7]*4,mode='reflect'),k[None,None],stride=4)[:,0]
    return R.to_img(z)
print(torch.cuda.get_device_name(),flush=True)
hs=[np.ascontiguousarray(a[:a.shape[0]//8*8,:a.shape[1]//8*8]) for a in R.fit_hr(38)]
pairs=[(h,synth(h)) for h in hs]+[(h,R.bicubic(h)) for h in hs[::2]]
net=R.load()
R.finetune(net,pairs,180,lr=.00007,seed=23)
R.save(net,'submission/edited.pt')

