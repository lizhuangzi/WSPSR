"""Paired sensitivity checks with independently drawn noise and alternative kernels."""
import cv2
import numpy as np
import torch
import resolve as R
from adapt import validation
from degrade import degrade


def make(h,sx,sy,sigma,quality,gamma):
    if sx:
        h=cv2.GaussianBlur(h,(0,0),sigmaX=sx,sigmaY=sy)
    x=(R.to_t(R.bicubic(h))**gamma)*255
    x+=sigma*torch.randn_like(x)
    lr=R.to_img(x/255)
    _,data=cv2.imencode('.jpg',lr[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,quality])
    return cv2.imdecode(data,1)[:,:,::-1]


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(1950)
    orig=R.load()
    net=R.load()
    net.load_state_dict(torch.load("submission/edited.pt",weights_only=True,map_location="cuda"))
    held=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()[40:]]
    for settings in ((0,0,0,61,1),(.6,1.4,7,61,1),(1,2,9,56,1),(.6,1.4,7,61,1.10)):
        pairs=[(h,make(h,*settings),R.bicubic(h)) for h in held]
        before=validation(orig,pairs)[:,0]
        after=validation(net,pairs)[:,0]
        print(settings,"mean base, edited, delta",before.mean(),after.mean(),(after-before).mean(),flush=True)
    for shape in [(8,8),(8,24),(24,16)]:
        a=np.arange(np.prod(shape)*3,dtype=np.uint8).reshape(*shape,3)
        b=degrade(a)
        assert b.dtype==np.uint8 and b.shape==(shape[0]//4,shape[1]//4,3) and np.array_equal(b,degrade(a))
    print("Passed small-array, shape, dtype, and repeatability checks.")


if __name__=="__main__":
    main()
