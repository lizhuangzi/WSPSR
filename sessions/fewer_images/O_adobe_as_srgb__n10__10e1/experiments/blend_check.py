import sys, torch, numpy as np, resolve as R
sys.path.insert(0,'work')
from degrade import degrade
net=R.load().to(memory_format=torch.channels_last)
a=torch.load('work/before_polish.pt',map_location='cpu',weights_only=True)
b=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
data=[]
for h in R.fit_hr()[38:]:
    h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
    data.append((R.to_t(h),R.to_t(degrade(h)),R.to_t(R.bicubic(h))))
for f in [0.,.5,1.]:
    net.load_state_dict({name:a[name].lerp(b[name],f) for name in a})
    scores=[]
    for y,xs,xb in data:
        scores.append([R.psnr_y(net(x[None].contiguous(memory_format=torch.channels_last))[0],y) for x in [xs,xb]])
    print('fraction of stage-6 update',f,'mean model/clean',np.mean(scores,0),flush=True)

