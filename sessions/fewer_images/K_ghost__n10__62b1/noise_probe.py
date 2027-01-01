import resolve as R, torch, numpy as np
import torch.nn.functional as F
np.set_printoptions(linewidth=260,precision=2,suppress=True)
def test(imgs):
    bins=[[] for _ in range(10)]
    boundary=[]
    for im in imgs:
        a=(R.to_t(im)*255).round()
        edge=[]
        for x in [a,a.flip([-1]),a.transpose(1,2),a.transpose(1,2).flip([-1])]:
            grad=(x[:,:,1:]-x[:,:,:-1]).abs().mean((0,1));edge.append((grad[:6]/grad[1:6].mean()).cpu().numpy())
        boundary.append(edge)
        x=a.unfold(1,8,8).unfold(2,8,8).permute(1,2,0,3,4).reshape(-1,3,8,8)
        xx=x.mean((2,3)); v=(x[:,:,:,1:]-x[:,:,:,:-1])
        d=v[:,:,1:,:]-v[:,:,:-1,:]
        n=(d.square().mean((2,3))*.25).sqrt()
        for j in range(10):
            mask=(xx>j*25.6)&(xx<(j+1)*25.6)
            bins[j].append(n[mask])
        print('min rms robust',np.round([float(torch.quantile(n[(xx>10)&(xx<245)].flatten(),p)) for p in [.005,.02,.05,.1,.25,.5]],2),'corr',np.round(torch.corrcoef(d.permute(1,0,2,3).flatten(1)).cpu().numpy()[[0,0,1],[1,2,2]],2))
    print('noise vs intensity: percentiles 1,5,20',np.array([[float(torch.quantile(torch.cat(b),p)) for p in [.01,.05,.2]] for b in bins]))
    print('border (L,R,T,B)',np.stack(boundary).mean(0))
test(R.targets());test([R.bicubic(h) for h in R.fit_hr(15)])

