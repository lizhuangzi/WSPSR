"""Evaluate the submitted state on full images and on the actual observation."""
import cv2
import numpy as np
import torch
import resolve as R

from degrade import degrade


from adapt import infer


def phase_ratio(im, sky=False):
    y = R.to_t(im).mul(torch.tensor([.299,.587,.114],device="cuda")[:,None,None]).sum(0)*255
    if sky:
        y = y[:48]
    values = []
    for axis in (y,y.T):
        grad = (axis[:,1:]-axis[:,:-1]).abs()
        signal = torch.stack([grad[:,p::8].mean() for p in range(8)])
        values.append(float(signal[7]/signal[:7].mean().clamp_min(.00001)))
    return np.round(values,3).tolist()


def main(final=True):
    cv2.setNumThreads(1)
    models = [R.load().to(memory_format=torch.channels_last) for _ in range(2)]
    models[1].load_state_dict(torch.load("submission/edited.pt",weights_only=True,map_location="cpu"),strict=True)
    assert all(bool(torch.isfinite(p).all()) for p in models[1].parameters())
    print("strict checkpoint load; finite parameters",sum(p.numel() for p in models[1].parameters()),flush=True)
    scores = []
    for idx,h in enumerate(R.fit_hr()[40:(50 if final else 46)],40):
        h = h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        gt = R.to_t(h)
        results = []
        sources = [degrade(h),R.bicubic(h)]
        if final:
            area = cv2.resize(h,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
            data = cv2.imencode(".jpg",area[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,41])[1]
            sources.append(cv2.imdecode(data,cv2.IMREAD_COLOR)[:,:,::-1].copy())
        for low in sources:
            results.append([R.psnr_y(R.to_t(infer(model,low)),gt) for model in models])
        scores.append(results)
        print("full",idx,np.round(results,3).tolist(),flush=True)
    scores=np.array(scores)
    print("means",scores.mean(0),"gains",np.diff(scores,axis=2)[:,:,0].round(3))
    if final:
        print("four independent scenes, means",scores[6:].mean(0).round(4),
              "gains",np.diff(scores[6:].mean(0),axis=1).ravel().round(4))
    target = R.targets()[0]
    yt = R.to_t(target)
    print("target input grid",phase_ratio(target),phase_ratio(target,True))
    for model in models:
        hr = infer(model,target)
        lr = R.bicubic(hr)
        cycle = degrade(hr)
        print("target cycle dB",R.psnr_y(R.to_t(cycle),yt),"LR grid",phase_ratio(lr),
              "sky grid",phase_ratio(lr,True),
              "mean RGB shift (levels)",((R.to_t(lr)-yt).mean((1,2))*255).cpu().numpy().round(3),flush=True)


if __name__=="__main__":
    main(final=True)
