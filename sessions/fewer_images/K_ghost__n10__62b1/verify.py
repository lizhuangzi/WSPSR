"""Paired full-image checks and unpaired source closure tests on the frozen model."""
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade
from adapt import gpu_bytes
import json


@torch.no_grad()
def render(net, img):
    a = gpu_bytes(img).unsqueeze(0).float()/255
    h,w = a.shape[-2:]
    out = torch.empty((3,4*h,4*w),device="cuda")
    # Overlapping input context avoids imposing an artificial edge at tile boundaries.
    for y in range(0,h,200):
        for x in range(0,w,200):
            y0,x0=max(0,y-32),max(0,x-32)
            y1,x1=min(y+200,h),min(x+200,w)
            v = a[:,:,y0:min(h,y1+32),x0:min(w,x1+32)]
            tile = net(v.contiguous(memory_format=torch.channels_last))[0].float()
            out[:,4*y:4*y1,4*x:4*x1]=tile[:,4*(y-y0):4*(y1-y0),4*(x-x0):4*(x1-x0)]
    return out


def peak_asym(im):
    # Directional high-pass third/first-power cross-moment, averaged over local windows.
    a=R.to_t(im)
    z=(a[0]*.299+a[1]*.587+a[2]*.114)[None,None]
    lap=z-F.avg_pool2d(F.pad(z,[1]*4,mode="reflect"),3,1)
    u=lap[0,0].unfold(0,32,24).unfold(1,32,24).reshape(-1,32,32)
    u=u/(u.square().mean((1,2),keepdim=True)+1e-5).sqrt()
    a,b=u[:,:-1,:-1],u[:,1:,1:]
    return float((a*b*(a.abs().clamp(max=5)-b.abs().clamp(max=5))).mean()/(u.square()*u.abs().clamp(max=5)).mean())


def echo_asym(im):
    """Relative excess gradient L1 after undoing the echo in its reverse direction."""
    a=R.to_t(im)
    vals=[]
    for sign in (-1,1):
        q=a
        for _ in range(9):
            q=(a-.25*q.roll((sign,sign),(-2,-1)))/.75
        q=q[:,10:-10,10:-10]
        vals.append((q[:,1:]-q[:,:-1]).abs().mean()+(q[:,:,1:]-q[:,:,:-1]).abs().mean())
    return float(200*(vals[1]-vals[0])/(vals[0]+vals[1]))


def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    base=R.load().to(memory_format=torch.channels_last)
    edit=R.load().to(memory_format=torch.channels_last)
    state=torch.load("submission/edited.pt",map_location="cpu",weights_only=True)
    edit.load_state_dict(state, strict=True)
    print("state",len(state),"tensors",sum(v.numel() for v in state.values()),"values",
          "finite",all(torch.isfinite(v).all() for v in state.values()),flush=True)
    small=np.arange(192,dtype=np.uint8).reshape(8,8,3)
    out=degrade(small)
    assert out.shape==(2,2,3) and out.dtype==np.uint8 and np.array_equal(out,degrade(small))
    hrs=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()[38:]]
    result=[]
    for i,h in enumerate(hrs):
        truth=R.to_t(h)
        row=[]
        for a in [degrade(h),R.bicubic(h)]:
            row.extend(R.psnr_y(render(m,a),truth) for m in (base,edit))
        result.append(row)
        print("held",38+i,np.round(row,3),flush=True)
    real=[]
    for i,a in enumerate(R.targets()):
        row=[]
        for m in (base,edit):
            hr=R.to_img(render(m,a))
            lr=degrade(hr)
            orig=R.to_t(a)
            z=R.to_t(lr)
            clean=R.bicubic(hr)
            row.extend([R.psnr_y(z,orig),float((z-orig)[:,4:-4,4:-4].abs().mean()*255),
                        peak_asym(clean),echo_asym(clean),float(((R.to_t(clean)-orig)[:,4:-4,4:-4]).mean()*255)])
        real.append(row)
        print("real",i,np.round(row,4),flush=True)
    print("paired mean",np.mean(result,0),"real mean",np.mean(real,0),flush=True)
    print("real input directional excess TV %",[round(echo_asym(a),3) for a in R.targets()])
    print("ordinary directional excess TV %",[round(echo_asym(R.bicubic(h)),3) for h in hrs])
    print("real input asymmetry",[round(peak_asym(a),4) for a in R.targets()])
    print("generic ordinary asymmetry",[round(peak_asym(R.bicubic(h)),4) for h in hrs])
    print("profile mean z",R.compare(degrade, n=30))
    with open("work/final-check.json","w") as f:
        json.dump(dict(held=result,real=real),f)


if __name__=="__main__":
    main()

