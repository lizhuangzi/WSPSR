import cv2, numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=165)
a=R.targets()[0]
print("target",a.shape,"GPU",torch.cuda.get_device_name(),flush=True)
def examine(a):
    t=R.to_t(a)*255
    print("rgb quantiles",torch.quantile(t.flatten(1),torch.tensor([0.,.0001,.001,.01,.1,.5,.9,.99,.999,.9999,1.],device='cuda'),dim=1).T.cpu().numpy())
    for c in t:
        h=torch.bincount(c.round().long().flatten(),minlength=256)
        print("absent",torch.where(h==0)[0].tolist(),"most",h.topk(10).indices.tolist(),"histbin16",h.view(-1,16).sum(1).tolist())
    y=.299*t[0]+.587*t[1]+.114*t[2]
    for f in [y,t[0]-y,t[2]-y]:
        for A in [f,f.T]:
            k=(A[:,1:]-A[:,:-1]).abs()
            print("grid",np.round([float(k[:,j::8].mean()) for j in range(8)],2))
    print("rgb corr",torch.corrcoef(t.flatten(1)).cpu().numpy())
    hp=t-F.avg_pool2d(F.pad(t[None],(1,1,1,1),'reflect'),3,1)[0]
    blocks=F.unfold(t[None],8,stride=8)[0].view(3,64,-1).std(1).mean(0)
    print("patch rgb sd",torch.quantile(blocks,torch.tensor([0.,.01,.05,.1,.25,.5,.75,.9],device='cuda')).tolist())
    for j in [0,1,2]:
        hi=F.unfold(hp[j:j+1][None],8,stride=8)[0].std(0)
        print("conditional hp", [round(float(hi[blocks<=torch.quantile(blocks,q)].mean()),2) for q in [.05,.1,.25,1.]])
    print("profile",R._one(a))
examine(a)
hrs=R.fit_hr()
print("shapes", [h.shape[:2] for h in hrs])
b=R.profile([R.bicubic(h) for h in hrs[:18]])
print("bicubic quantiles", {k: np.quantile(v,[.1,.5,.9]).round(3).tolist() for k,v in b.items()})



