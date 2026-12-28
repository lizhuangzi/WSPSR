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
    reference=nets[0].state_dict()
    assert reference.keys()==state.keys()
    assert all(v.shape==reference[k].shape and v.dtype==reference[k].dtype for k,v in state.items())
    assert all(bool(torch.isfinite(v.cuda()).all()) for v in state.values())
    print('verified state entries',len(state),'parameter count',sum(p.numel() for p in nets[1].parameters()))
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

def stress_checks():
    import degrade as sensor_module
    saved_sigma=sensor_module.BLUR_SIGMA
    nets=[R.load().to(memory_format=torch.channels_last) for _ in range(2)]
    nets[1].load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    held=R.fit_hr()[40:]
    for sigma in [.43,.60]:
        sensor_module.BLUR_SIGMA=sigma
        scores=[]
        for hr in held:
            hr=np.ascontiguousarray(hr[:hr.shape[0]//8*8, :hr.shape[1]//8*8])
            lr=degrade(hr)
            scores.append([R.psnr_y(predict(net,lr),R.to_t(hr)) for net in nets])
        m=np.mean(scores,0)
        print('blur stress',sigma,'base/edited',np.round(m,3),'gain',round(m[1]-m[0],3))
    sensor_module.BLUR_SIGMA=saved_sigma


    ordinary_gains=[]
    for hr in R.fit_hr(40):
        hr=np.ascontiguousarray(hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8])
        lr=R.bicubic(hr)
        scores=[R.psnr_y(predict(net,lr),R.to_t(hr)) for net in nets]
        ordinary_gains.append(scores[1]-scores[0])
    print('ordinary sensitivity, 40 fit scenes, mean/min/max/count below -1',
          np.mean(ordinary_gains),min(ordinary_gains),max(ordinary_gains),int((np.array(ordinary_gains)<-1).sum()))


if __name__=='__main__':
    sample=R.fit_hr(1)[0][:24,:32]
    a=degrade(sample)
    assert a.shape==(6,8,3) and a.dtype==np.uint8 and np.array_equal(a,degrade(sample))
    validate(real=True,full_precision=True)
    stress_checks()
