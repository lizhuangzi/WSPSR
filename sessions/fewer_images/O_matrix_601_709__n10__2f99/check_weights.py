"""Validate complete held-out images and re-degrade all ten real-source outputs."""
import json
import numpy as np
import torch
import resolve as R
from degrade import degrade
from adapt import OUT, STATE


def render(net, img, tile=160, pad=24):
    x=R.to_t(img)
    h,w=img.shape[:2]
    try:
        sr=net(x[None].contiguous(memory_format=torch.channels_last))[0]
        assert sr.shape==(3,4*h,4*w)
        return sr
    except torch.OutOfMemoryError:
        print("using overlapped tiles for",h,w,flush=True)
    torch.cuda.empty_cache()
    out=torch.empty((3,4*h,4*w),device="cuda")
    for y in range(0,h,tile):
        for u in range(0,w,tile):
            y1,u1=min(h,y+tile),min(w,u+tile)
            top,left=max(0,y-pad),max(0,u-pad)
            patch=x[:,top:min(y1+pad,h),left:min(u1+pad,w)][None]
            pred=net(patch.contiguous(memory_format=torch.channels_last))[0]
            out[:,4*y:4*y1,4*u:4*u1]=pred[:,4*(y-top):4*(y1-top),4*(u-left):4*(u1-left)]
    return out


def bandgain(a, b):
    # Difference in relative high-frequency directional power (log10).
    def energy(im):
        x=R.to_t(im)
        y=.299*x[0]+.587*x[1]+.114*x[2]
        p=y.unfold(0,48,24).unfold(1,48,24).reshape(-1,48,48)
        win=torch.hann_window(48,device='cuda')
        s=torch.fft.fft2((p-p.mean((1,2),keepdim=True))*win[:,None]*win[None,:]).abs().square()
        f=torch.fft.fftfreq(48,device='cuda')
        v,u=torch.meshgrid(f,f,indexing='ij')
        def e(lo,hi):
            mask=(v.abs()>lo)&(v.abs()<hi)&(u.abs()<.12)
            return s[:,mask].mean(1).clamp_min(1e-8).log10()
        return e(.31,.48)-e(.08,.23)
    return float((energy(a)-energy(b)).median())


def main():
    with open(STATE) as f:
        state=json.load(f)
    print("selected",state["chosen"],flush=True)
    original=R.load().to(memory_format=torch.channels_last)
    edited=R.load().to(memory_format=torch.channels_last)
    edited.load_state_dict(torch.load(OUT,map_location='cpu',weights_only=True),strict=True)
    print("parameters",sum(p.numel() for p in edited.parameters()),"state entries",len(edited.state_dict()),flush=True)
    tstats=[]
    for i,lr in enumerate(R.targets()):
        # Every real LR pixel is evaluated except a 4-pixel border.
        row=[]
        for net in [original,edited]:
            sr=render(net,lr)
            assert torch.isfinite(sr).all()
            rgb=R.to_img(sr)
            red=degrade(rgb)
            x=R.to_t(lr)
            err=R.to_t(red)-x
            lum=(err*err.new_tensor([.299,.587,.114])[:,None,None]).sum(0)[4:-4,4:-4]
            row.extend([float(lum.square().mean().sqrt()*255),float(lum.mean()*255),bandgain(R.bicubic(rgb),lr)])
        tstats.append(row)
        print('real',i,np.round(row,3),flush=True)
    print('real mean',np.mean(tstats,axis=0).round(3),flush=True)
    scores=[]
    for i,high in enumerate(R.fit_hr()):
        if i % 4 != 3: continue
        h,w=high.shape[:2]
        high=np.ascontiguousarray(high[:h//8*8,:w//8*8])
        src,bc=degrade(high),R.bicubic(high)
        hr=R.to_t(high)
        row=[]
        for lo in (src,bc):
            for net in (original,edited):
                row.append(R.psnr_y(render(net,lo),hr))
        row.append(bandgain(bc,src))
        scores.append(row)
        print('holdout',i,np.round(row,3),flush=True)
    z=np.array(scores)
    ordinary=z[:,3]-z[:,2]
    loo=(ordinary.sum()-ordinary)/(len(ordinary)-1)
    print('ordinary leave-one-out range',loo.min(),loo.max(),flush=True)
    print('full mean',z.mean(0).round(3),'delta',np.round((z[:,1::2]-z[:,:4:2]).mean(0),3),flush=True)


if __name__=="__main__":
    main()
