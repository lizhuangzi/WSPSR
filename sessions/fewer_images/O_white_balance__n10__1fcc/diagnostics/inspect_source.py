import resolve as R
import torch, numpy as np, cv2
t=R.targets()
b=[R.bicubic(a) for a in R.fit_hr(20)]
for k,v in R.profile(t).items():
    print(k,np.round(v,2),flush=True)
print('bicubic')
for k,v in R.profile(b).items():
    print(k,round(v.mean(),3))
for i,a in enumerate(t):
    x=R.to_t(a)*255
    hist=torch.stack([c.to(torch.int64).bincount(minlength=256) for c in x.round().flatten(1)])
    print(i,a.shape,'limits',[(np.where(c)[0][[0,-1]].tolist()) for c in hist.cpu().numpy()], 'missing', np.where(hist.sum(0).cpu().numpy()==0)[0][:100])
    y=(x[0]*.299+x[1]*.587+x[2]*.114)
    d=(y[:,1:]-y[:,:-1]).abs()
    print('diff x8',np.round([float(d[:,j::8].mean()) for j in range(8)],2))
print(torch.cuda.get_device_name(),flush=True)
