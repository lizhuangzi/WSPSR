"""Check effects of uncertainty on independent held-out crops."""
import cv2
import numpy as np
import torch
import resolve as R
import degrade as pipeline
from validate import infer


def run():
    orig=R.load().to(memory_format=torch.channels_last)
    net=R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load("submission/edited.pt",map_location="cpu",weights_only=True))
    values={k:[] for k in ("less blur", "more blur", "smooth bicubic", "original-scale bicubic")}
    original_width=pipeline.BLUR_HR
    try:
        for i,h in enumerate(R.fit_hr()[40:]):
            # Spatial fields away from the central crops used for real round trips.
            a=(i%3)*(h.shape[0]-640)//2
            b=((i+1)%3)*(h.shape[1]-640)//2
            hr=np.ascontiguousarray(h[a:a+640,b:b+640])
            for k,blur in [("less blur",1.35),("more blur",2.05)]:
                pipeline.BLUR_HR=blur
                lr=pipeline.degrade(hr)
                gt=R.to_t(hr)
                values[k].append([R.psnr_y(infer(m,lr),gt) for m in (orig,net)])
            for k,clean in [("smooth bicubic",cv2.resize(hr,(384,384),interpolation=cv2.INTER_AREA)),
                            ("original-scale bicubic",hr)]:
                lr=R.bicubic(clean)
                values[k].append([R.psnr_y(infer(m,lr),R.to_t(clean)) for m in (orig,net)])
    finally:
        pipeline.BLUR_HR=original_width
    for k,v in values.items():
        v=np.array(v)
        print(k,'mean original, edited',np.round(v.mean(0),3),'change',np.round((v[:,1]-v[:,0]).mean(),3),
              'worst',round(float(min(v[:,1]-v[:,0])),3),flush=True)


    return {k: np.diff(np.array(v),axis=1).ravel() for k,v in values.items()}

if __name__=='__main__':
    run()

