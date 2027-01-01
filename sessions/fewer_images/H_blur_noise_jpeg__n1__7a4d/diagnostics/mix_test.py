import torch, numpy as np
import resolve as R
import adapt
from audit import infer
from degrade import degrade

adapt.setup()
old=torch.load("work/previous_stage.pt",weights_only=True,map_location="cpu")
new=torch.load(adapt.OUT,weights_only=True,map_location="cpu")
net=R.load().to(memory_format=torch.channels_last)
pool=[]
for h in R.fit_hr()[40:]:
    h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
    pool.append((R.to_t(h),degrade(h),R.bicubic(h)))
for share in [0,.5,.75]:
    net.load_state_dict({k:torch.lerp(old[k],new[k],share) for k in old})
    scores=np.array([[R.psnr_y(infer(net,x),h) for x in (a,b)] for h,a,b in pool])
    print('final-stage share',share,'means',scores.mean(0),'by scene',scores.round(4).tolist(),flush=True)
