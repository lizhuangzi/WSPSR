import numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True)
def curves(im):
    x=R.to_t(im)
    patches=x.unfold(1,7,5).unfold(2,7,5).permute(1,2,0,3,4).reshape(-1,3,49)
    means=patches.mean(2)
    contrast=patches.std(2)
    # need a meaningful intensity excursion on two channels and different relative excursions
    patches=patches[(contrast.sort(1).values[:,1]>.045)&(means.min(1).values>.02)&(contrast.max(1).values>.07)]
    if len(patches)<10:return None
    vals=[]
    for exp in np.arange(.5,1.551,.05):
        # remove nuisance color and linear scaling, measure collinearity
        x=patches.clamp_min(.0002).pow(exp)
        norm=(x-x.mean(2,keepdim=True))/x.std(2,keepdim=True).clamp_min(.012)
        cov=norm@norm.transpose(1,2)/48
        ev=torch.linalg.eigvalsh(cov)
        vals.append((ev[:,:2].sum(1)/ev[:,2].clamp_min(1e-9)).clamp_min(1e-7))
    vals=torch.stack(vals)
    ix=(vals[10]<.08)&(vals[10]>.00002)
    if ix.sum()<10:return None
    # equal per-patch vote in log residual, restricted to high-leverage patches
    leverage=(vals[0]+vals[-1]-2*vals[10])/(vals[10]+.00005)
    for m in [ix,ix&(leverage>.15)]:
        if m.sum()>3:
            curve=(vals[:,m]+.00005).log().mean(1)
            q=curve.argmin()
            print(int(m.sum()),round(.5+int(q)*.05,2),round(float(curve[10]-curve[q]),3),end=' | ')
    print()
for im in R.targets():curves(im)
print('CONTROL')
for h in R.fit_hr(12):curves(R.bicubic(h))

