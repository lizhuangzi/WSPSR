import numpy as np, torch
import resolve as R
import torch.nn.functional as F
torch.set_num_threads(1)
R.save(R.load(), 'submission/edited.pt')
t=R.targets()
hrs=R.fit_hr()
b=[R.bicubic(h) for h in hrs[:28]]
print([a.shape for a in hrs], flush=True)
for name,imgs in [('source',t),('bic',b)]:
    prof=R.profile(imgs)
    print(name)
    for k,v in prof.items():
        print(k, np.round([np.mean(v),np.std(v),np.min(v),np.max(v)],3))
    allhist=[]
    for i,img in enumerate(imgs):
        x=R.to_t(img)*255
        hist=torch.stack([torch.bincount(v.round().long().flatten(),minlength=256) for v in x])
        allhist.append(hist)
        d=(x[:,:,1:]-x[:,:,:-1]).abs().mean(0)
        phase=[float(d[:,j::8].mean()) for j in range(8)]
        if i<10:print(i,img.shape,'range',x.amin((1,2)).tolist(),x.amax((1,2)).tolist(),'mean',x.mean((1,2)).tolist(),'levels',(hist>0).sum(1).tolist(),'grid',np.round(phase,2))
    hs=sum(allhist)
    for h in hs:
        print('absent',torch.where(h==0)[0].tolist(),'rare', torch.where(h<20)[0].tolist(), 'ends', h[:16].tolist(),h[-16:].tolist())

