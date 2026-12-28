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

from adapt import rectify
R.compare(degrade,30)
import resolve as R, numpy as np
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=170)
def evaluate_inverse():
    sets=[R.targets(),[degrade(h) for h in R.fit_hr(30)]]
    profiles=[]
    for arr in sets:
        recovered=[]
        for a in arr:
            low=rectify(R.to_t(a),steps=32)
            recovered.append(R.to_img(low))
        profiles.append(R.profile(recovered))
    basic=R.profile([R.bicubic(h) for h in R.fit_hr(30)])
    for k in profiles[0]:
        a,b=profiles[0][k],profiles[1][k]
        z=(a.mean()-b.mean())/np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b)+1.e-12)
        print(k,'rect target/model/base',np.round([a.mean(),b.mean(),basic[k].mean()],3),'z',round(z,2))
evaluate_inverse()

