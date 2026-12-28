import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

np.set_printoptions(precision=3, suppress=True, linewidth=180)


def predict(net, low):
    with torch.autocast('cuda', dtype=torch.float16):
        return net(R.to_t(low)[None].contiguous(memory_format=torch.channels_last))[0].float()


def validate(real=True, full_precision=False):
    nets = [R.load().to(memory_format=torch.channels_last) for _ in range(2)]
    state = torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    nets[1].load_state_dict(state,strict=True)
    del state
    def infer(net, low):
        if full_precision: return net(R.to_t(low)[None].contiguous(memory_format=torch.channels_last))[0]
        return predict(net, low)
    scores = []
    for i, hr in enumerate(R.fit_hr()[40:]):
        hr=np.ascontiguousarray(hr[:hr.shape[0]//8*8, :hr.shape[1]//8*8])
        t=R.to_t(hr)
        row = [R.psnr_y(infer(net,lr),t) for lr in [degrade(hr),R.bicubic(hr)] for net in nets]
        scores.append(row)
        print('held',40+i,np.round(row,3),flush=True)
    print('means',np.mean(scores,axis=0),'delta mean',np.mean(scores,axis=0)[1::2]-np.mean(scores,axis=0)[::2])
    print('gains',np.array(scores)[:,1::2]-np.array(scores)[:,::2])
    if real:
        measures=[]
        for lr in R.targets():
            row=[]
            raw=R.to_t(lr)
            for net in nets:
                out=infer(net,lr).clamp(0,1)
                roundtrip=R.to_t(degrade(R.to_img(out)))
                diff=(roundtrip-raw)[:,6:-6,6:-6]*255
                row.extend([float(diff.square().mean().sqrt()),float(diff.abs().mean()),float(diff.mean())])
                low=F.interpolate(out[None],scale_factor=.25,mode='bicubic',align_corners=False,antialias=True)
                hp=(low-F.avg_pool2d(F.pad(low,(1,1,1,1),'reflect'),3,1))[0]
                row.extend([float(F.cosine_similarity(hp[1].flatten(),hp[c].flatten(),dim=0)) for c in [0,2]])
            measures.append(row)
        print('real mean: cycle rmse, mae, signed, rg, bg per net',np.mean(measures,0))
        print('real median',np.median(measures,0))
        print('real RMSE improved',int((np.array(measures)[:,0]>np.array(measures)[:,5]).sum()),'of',len(measures))

if __name__=='__main__':
    validate()

import torch, numpy as np, resolve as R
from degrade import degrade
np.set_printoptions(precision=4,suppress=True)
def fit_width(img):
    # Reflect the two blue edge columns into the observed interior, minimizing
    # their difference across the entire height, excluding the corners.
    x=R.to_t(img)[2]*255
    e=[]
    for v in [x,x.flip([1]),x.T,x.T.flip([1])]:
        w=v.shape[1]
        if w<240:continue
        v=v[8:-8].T
        q=torch.linspace(.010,.014,161,device='cuda')
        # Continuous mirror axis in the output pixel coordinate system.
        phase=q*(w-1)/(1+q)
        cols=torch.arange(2,device='cuda')[:,None]
        pos=phase-cols
        u=pos.floor().long()
        ref=torch.lerp(v[u],v[u+1],(pos-u)[...,None])
        residual=(ref-v[:2,None])
        detail=(v[u+1]-v[u]).abs().mean((0,2)).clamp(min=.3)
        ratio=residual.abs().mean((0,2))/detail
        idx=int(ratio.argmin())
        e.append([w,float(q[idx]),float(phase[idx]),float(ratio[idx]),float(residual[:,idx].square().mean().sqrt())])
    return e
for name,images in [('target',R.targets()),('model',[degrade(h) for h in R.fit_hr(20)])]:
    fits=np.array(sum([fit_width(im) for im in images],[]))
    print(name,'scale, symmetry-axis*2, normalized residual, residual in levels')
    for w in [510,338,336,288,266]:
        part=fits[fits[:,0]==w,1:]
        if len(part):print(w,len(part),np.median(part,0))
    print(name,'overall',np.quantile(fits[:,1:],[.1,.5,.9],axis=0))

import torch, numpy as np, resolve as R
import torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=2,suppress=True)
def summary(ims,align):
    hist=torch.zeros(5,41,41,device='cuda')
    byscene=[]
    for a in ims:
        x=R.to_t(a)*255
        c,h,w=x.shape
        if align:
            y=torch.linspace(-1,1,h,device='cuda');u=torch.linspace(-1,1,w,device='cuda')
            yy,xx=torch.meshgrid(y,u,indexing='ij')
            g=torch.stack([xx,yy],-1)[None]/x.new_tensor([.988,1,1.012])[:,None,None,None]
            x=F.grid_sample(x[:,None],g,align_corners=True,mode='bilinear',padding_mode='reflection')[:,0]
        x=F.avg_pool2d(x[None],5,2)[0]
        rg,bg=(x[0]-x[1]).round().long(),(x[2]-x[1]).round().long()
        scene=[]
        for i,(l,r) in enumerate([(0,30),(30,90),(90,180),(180,225),(225,256)]):
            mask=(x[1]>=l)&(x[1]<r)&(rg.abs()<=20)&(bg.abs()<=20)
            counts=torch.bincount((rg[mask]+20)*41+bg[mask]+20,minlength=41**2).reshape(41,41).float()
            hist[i]+=counts/counts.sum().clamp(min=1)
            scene.append(tuple(np.array(np.unravel_index(int(counts.argmax()),(41,41)))-20))
        byscene.append(scene)
    for a in hist:
        p=F.avg_pool2d(a[None,None],3,1,padding=1)[0,0]
        idx=int(p.argmax())
        print((idx//41-20,idx%41-20),end=' ')
    print('individual bright neutral modes',np.array(byscene)[:,-1].tolist())
for tag,ims,align in [('target',R.targets(),True),('generic',[R.bicubic(h) for h in R.fit_hr(35)],False)]:
    print(tag);summary(ims,align)

from pathlib import Path
Path('work/phase1.done').write_text('2000 steps, seed 1208')
