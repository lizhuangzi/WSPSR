import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from domain_probe2 import Evidence
from adapt import gain_map
from degrade import degrade
def main():
    torch.backends.cudnn.allow_tf32=True
    n=R.load()
    n.load_state_dict(torch.load('work/learning.pt',map_location='cuda',weights_only=True))
    c=Evidence().cuda();c.load_state_dict(torch.load('work/cue.pt',map_location='cuda',weights_only=True))
    hs=R.fit_hr(38)
    def stats(a):
        x=R.to_t(a)[None];f=c(n.model[0](x)).squeeze().clamp(0,1)
        z=x.mean(1,keepdim=True)
        v=F.avg_pool2d(z.square(),11,1,5)-F.avg_pool2d(z,11,1,5).square()
        sd=v.clamp_min(0).sqrt()[0,0]
        return [float(f.mean())]+[float(f[(sd>lo)&(sd<=hi)].mean()) for lo,hi in [(0,.015),(.015,.05),(.05,.12),(.12,1)]]
    def candidate(h,sig,k):
        x=R.to_t(h)[None];h,w=x.shape[-2:]
        t=torch.arange(-8,9,device='cuda')
        if sig:
            g=(-.5*(t/sig)**2).exp();g/=g.sum()
            x=F.conv2d(F.pad(x,(8,8,0,0),mode='reflect'),g.view(1,1,1,-1).repeat(3,1,1,1),groups=3)
            x=F.conv2d(F.pad(x,(0,0,8,8),mode='reflect'),g.view(1,1,-1,1).repeat(3,1,1,1),groups=3)
        if k=='box':x=F.avg_pool2d(x,4,4)
        elif k=='linear':x=F.interpolate(x,scale_factor=.25,mode='bilinear',align_corners=False,antialias=True)
        else:x=F.interpolate(x,scale_factor=.25,mode='bicubic',align_corners=False,antialias=True)
        return R.to_img((x[0].clamp(0,1)*gain_map(*x.shape[-2:])).clamp(0,1))
    def print_stats(ims,label):
        s=np.array([stats(a) for a in ims])
        print(label,'global and four local contrast bands',np.round(np.nanmean(s,0),3),'SEM',np.round(np.nanstd(s,0)/len(s)**.5,3),flush=True)
    print_stats(R.targets(),'source')
    for k,ss in [('cubic',[0,.6,1.,1.35,1.6]),('box',[.6,1,1.4,1.8]),('linear',[0,.7])]:
        for sig in ss:print_stats([candidate(h,sig,k) for h in hs],f'{k} {sig}')
main()
