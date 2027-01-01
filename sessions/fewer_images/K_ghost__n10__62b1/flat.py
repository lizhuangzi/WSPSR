import resolve as R, torch, numpy as np
import torch.nn.functional as F
np.set_printoptions(linewidth=240,precision=2,suppress=True)
t=R.targets(); hs=R.fit_hr(22); bs=[R.bicubic(h) for h in hs]
for name,ims in [('t',t),('b',bs)]:
    for rad in [1,4]:
        fs=[]; ds=[]; cross=[]; vv=[]; ps=[]
        for im in ims:
            x=(R.to_t(im)*255).round()[None]
            diff=F.max_pool2d(x,2*rad+1,1,rad)+F.max_pool2d(-x,2*rad+1,1,rad)
            flat=(diff==0)
            hist=torch.stack([torch.bincount(a[m].long(),minlength=256) for a,m in zip(x[0],flat[0])])
            fs.append(hist.cpu().numpy())
            # horizontal dark/smooth patches where max-min <=3, per phase diff
            d=(x[:,:,:,1:]-x[:,:,:,:-1]).square()
            m=((diff[:,:,:,1:]<=4)&(diff[:,:,:,:-1]<=4))
            ds.append([float(d[:,:,:,j::2][m[:,:,:,j::2]].mean()) for j in range(2)])
            # bright means and percentiles
            vv.append(torch.quantile(x.flatten()[::13],torch.tensor([.01,.1,.25,.5,.75,.9,.99],device='cuda')).cpu().numpy())
        h=np.sum(fs,axis=(0,1))
        print(name,rad,'flat hist',h,'avg q',np.mean(vv,0),'phase',np.array(ds).mean(0))

