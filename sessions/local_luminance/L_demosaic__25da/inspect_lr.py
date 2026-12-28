import numpy as np
import torch
import resolve as R

net = R.load()
R.save(net, "submission/edited.pt")
targets = R.targets()
hrs = R.fit_hr()
print("HR sizes", [i.shape[:2] for i in hrs], flush=True)
print("target sizes", [i.shape[:2] for i in targets])
bic = [R.bicubic(i) for i in hrs[:20]]
p, q = R.profile(targets), R.profile(bic)
for k in p:
    print(k, "target/bic/z", np.round([p[k].mean(), q[k].mean(), (p[k].mean()-q[k].mean()) / (1e-7+(p[k].var()/19+q[k].var()/19)**.5)],3))
for ds in (targets,bic):
    hs, phase, pixels = [], [], []
    for a in ds:
        x = R.to_t(a)*255
        hs.append(torch.stack([torch.bincount(x[i].round().long().flatten(),minlength=256) for i in range(3)]))
        yy = (x*torch.tensor([.299,.587,.114],device="cuda")[:,None,None]).sum(0)
        phase.append([[float((v[:,1:]-v[:,:-1]).abs()[:,i::8].mean()) for i in range(8)] for v in (yy, yy.T)])
        pixels.append([round(float(x[i].mean()),1) for i in range(3)])
    counts=torch.stack(hs).sum(0).cpu().numpy()
    print("mean RGB", np.mean(pixels,0), "zeros", [np.where(c==0)[0].tolist() for c in counts])
    print("edges", np.round(np.mean(phase,0),3))
    print("hist", (counts.sum(0)/counts.sum()*1000).round(1))
print(torch.cuda.get_device_name(), flush=True)
