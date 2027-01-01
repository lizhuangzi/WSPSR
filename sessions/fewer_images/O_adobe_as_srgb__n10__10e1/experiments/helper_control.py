import signal, sys, numpy as np, resolve as R, torch
sys.path.insert(0,'work')
from degrade import degrade
hrs=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()]
pairs=[]
for h in hrs[:38]:
    d=degrade(h); b=R.bicubic(h)
    pairs.extend([(h,d),(h,d),(h,b)])
net=R.load()
signal.alarm(360)
print(R.finetune(net,pairs,steps=320,lr=1.5e-4,seed=881),flush=True)
signal.alarm(0)
scores=[]
for h in hrs[38:]:
    gt=R.to_t(h)
    scores.append([R.psnr_y(net(R.to_t(l)[None])[0],gt) for l in [degrade(h),R.bicubic(h)]])
print('short generic fine-tune: 12 full images, model/clean',np.array(scores),'mean',np.mean(scores,axis=0),flush=True)


