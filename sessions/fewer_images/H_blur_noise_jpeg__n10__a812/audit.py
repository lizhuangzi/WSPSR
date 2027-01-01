"""Full-image audit of the delivered state dict on the remote case."""
from pathlib import Path
import cv2
import numpy as np
import torch
import resolve as R
from degrade import degrade


def render(net,img,side=160,halo=24):
    x=R.to_t(img)
    _,h,w=x.shape
    out=x.new_empty(3,4*h,4*w)
    for y in range(0,h,side):
        for z in range(0,w,side):
            yy,zz=min(y+side,h),min(z+side,w)
            top,left=max(0,y-halo),max(0,z-halo)
            crop=x[:,top:yy+halo,left:zz+halo]
            pred=net(crop[None])[0]
            out[:,4*y:4*yy,4*z:4*zz]=pred[:,4*(y-top):4*(yy-top),4*(z-left):4*(zz-left)]
    return out


def seams(img):
    y=(R.to_t(img)*torch.tensor([.299,.587,.114],device="cuda")[:,None,None]).sum(0)
    values=[]
    for a in [y,y.T]:
        d=(a[:,1:]-a[:,:-1]).abs()
        phase=torch.stack([d[:,k::8].mean() for k in range(8)])
        values.append(float(phase[7]/phase[:7].mean()))
    return np.mean(values)


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net=R.load()
    held=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()[40:]]
    pairs=[(h,degrade(h),R.bicubic(h)) for h in held]
    targets=R.targets()
    print("profiles of full delivered model and bicubic",flush=True)
    R.compare(degrade, n=40)
    for condition in ("base","edited"):
        if condition=="edited":
            state=torch.load("submission/edited.pt",map_location="cpu",weights_only=True)
            net.load_state_dict(state,strict=True)
            print("verified",len(state),"state tensors",sum(v.numel() for v in state.values()),"elements")
        scores=[]
        synthetic=[]
        for h,source,clean in pairs:
            ref=R.to_t(h)
            sr=render(net,source)
            scores.append([R.psnr_y(sr,ref),R.psnr_y(render(net,clean),ref)])
            raw=R.bicubic(R.to_img(sr))
            synthetic.append([seams(source),seams(raw),seams(clean),float(raw.mean()-source.mean())])
        print(condition,"synthetic [input seam, reconstructed seam, true seam, RGB change]",
              np.mean(synthetic,0),flush=True)
        target_scores=[]
        for obs in targets:
            sr=R.to_img(render(net,obs))
            raw=R.bicubic(sr)
            pred=degrade(sr)
            target_scores.append([seams(obs),seams(raw),R.psnr_y(R.to_t(pred),R.to_t(obs)),
                                  (raw.mean()-obs.mean())])
        print(condition,"held",np.round(scores,3).tolist(),"avg",np.mean(scores,0),flush=True)
        print(condition,"target [input seam, reconstructed seam, cycle dB, RGB mean difference]",
              np.round(target_scores,3).tolist(),"avg",np.mean(target_scores,0),flush=True)
        roi=targets[0][:192,:224]
        exact=net(R.to_t(roi)[None])[0]
        tiled=render(net,roi)
        print(condition,"tiling mean absolute code difference",float((exact-tiled).abs().mean()*255),flush=True)


if __name__=="__main__":
    main()
