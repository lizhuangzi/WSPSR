import numpy as np
import torch
import resolve as R

def main():
    net = R.load()
    R.save(net, "submission/edited.pt")
    t = R.targets()
    h = R.fit_hr(32)
    print("hardware",torch.cuda.get_device_name(),torch.cuda.mem_get_info(),flush=True)
    b = [R.bicubic(a) for a in h]
    def stats(ims):
        s = R.profile(ims)
        return s
    T, B = stats(t), stats(b)
    for k in T:
        z = (T[k].mean()-B[k].mean()) / (T[k].var(ddof=1)/len(t)+B[k].var(ddof=1)/len(b)+1e-12)**.5
        print(k, *(round(v,3) for v in [T[k].mean(),B[k].mean(),z]))
    for i,a in enumerate(t):
        u = torch.from_numpy(a).cuda().float()
        cs=u.reshape(-1,3)
        print(i, a.shape, cs.amin(0).tolist(),cs.amax(0).tolist(),cs.mean(0).round().tolist(), [len(torch.unique(v)) for v in cs.T])
    for label,ims in [('source',t),('generic',b)]:
        hist=torch.stack([sum(torch.bincount(torch.from_numpy(a[:,:,c].copy()).cuda().flatten().long(),minlength=256) for a in ims) for c in range(3)])
        for ch in hist:
            print(label,'missing',torch.where(ch==0)[0].tolist(),'rarest',ch.argsort()[:25].tolist())
    print("sizes", [a.shape[:2] for a in h])
main()
