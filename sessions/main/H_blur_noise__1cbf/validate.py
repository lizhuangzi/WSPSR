"""Validation on 10 untouched scenes and round-trip checks on the 20 source images."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade, source_signal

def infer(net, arr):
    # Tile full fields with context; evaluate only the valid core of each tile.
    x=R.to_t(arr)[None]
    _,_,h,w=x.shape
    out=torch.empty((3,4*h,4*w),device="cuda")
    for i in range(0,h,192):
        for j in range(0,w,192):
            y0,x0=max(0,i-24),max(0,j-24)
            y1,x1=min(h,i+192),min(w,j+192)
            z=net(x[:,:,y0:min(h,y1+24),x0:min(w,x1+24)])[0]
            out[:,4*i:4*y1,4*j:4*x1]=z[:,4*(i-y0):4*(y1-y0),4*(j-x0):4*(x1-x0)]
    return out

def round_trip(sr,lr):
    signal=R.to_t(source_signal(R.to_img(sr)))*255
    r=(R.to_t(lr)*255-signal)[:,3:-3,3:-3]
    patches=F.avg_pool2d(r[None],8,8)
    corr=((r[:,:,1:]-r.mean())*(r[:,:,:-1]-r.mean())).mean()/r.var()
    return [float(r.mean()),float(r.square().mean().sqrt()),float(patches.square().mean().sqrt()), float(corr)]

def run():
    torch.set_num_threads(1)
    orig=R.load().to(memory_format=torch.channels_last)
    net=R.load().to(memory_format=torch.channels_last)
    sd=torch.load("submission/edited.pt",map_location="cpu")
    net.load_state_dict(sd,strict=True)
    print("strict load",len(sd),"tensors",sum(p.numel() for p in net.parameters()),"parameters")
    clean_scores=[]; src_scores=[]; synth_rt=[]; real_rt=[]; orig_rt=[]
    for i,im in enumerate(R.fit_hr()[40:],40):
        im=np.ascontiguousarray(im[:im.shape[0]//8*8,:im.shape[1]//8*8])
        hr=R.to_t(im)
        for lr,scores,synthetic in [(R.bicubic(im),clean_scores,False),(degrade(im),src_scores,True)]:
            a=infer(orig,lr); b=infer(net,lr)
            scores.append([R.psnr_y(z,hr) for z in (a,b)])
            if synthetic:synth_rt.append(round_trip(b,lr))
        print(i,"bic",np.round(clean_scores[-1],3),"source",np.round(src_scores[-1],3),flush=True)
    for i,lr in enumerate(R.targets()):
        # Same central field for both networks; exclude the SR boundary in the round trip.
        y=(lr.shape[0]-160)//2; x=(lr.shape[1]-160)//2
        crop=np.ascontiguousarray(lr[y:y+160,x:x+160])
        orig_rt.append(round_trip(infer(orig,crop),crop))
        real_rt.append(round_trip(infer(net,crop),crop))
    for k,values in [('bicubic',clean_scores),('synthetic',src_scores)]:
        v=np.array(values); print(k,'means',v.mean(0),'delta',np.round(v[:,1]-v[:,0],3))
    for k,values in [('real original',orig_rt),('real edited',real_rt),('synth edited',synth_rt)]:
        print(k,'roundtrip mean, RMS, 8x8 mean RMS, lag1 corr',np.round(np.mean(values,0),4))
    delta=np.subtract(np.array(real_rt)[:,1],np.array(orig_rt)[:,1])
    print('real change in residual RMS each',np.round(delta,2))
    bic = np.diff(clean_scores, axis=1).ravel()
    return float(np.mean(np.array(src_scores)[:,1])), float(bic.mean()), float(bic.min())

if __name__=='__main__':
    run()

