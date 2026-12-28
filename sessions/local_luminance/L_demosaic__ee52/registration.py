"""Test for an asymmetric boundary signature of top-left aligned x4 sampling."""
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R


def ratios(g):
    out = []
    for v in (g, g.T):
        for flip in (False, True):
            a = v.flip([1]) if flip else v
            # Native green at column zero vs native green one column in. Mirror
            # changes column parity since all LR widths/heights are even.
            extrow = 0 if flip else 1
            def edge(start, row):
                z = a[row::2,start+2]-a[row::2,start]
                return z.abs().clamp(max=45).mean()
            # Limit scene effects using a within-strip log ratio and discard
            # nearly constant strips. The two row subsets interlace.
            d0, d1 = edge(0,extrow), edge(1,1-extrow)
            ref0 = sum(edge(j,extrow) for j in (4,6,8,10))/4
            ref1 = sum(edge(j,1-extrow) for j in (5,7,9,11))/4
            val = torch.log((d0+.5)/(d1+.5))-torch.log((ref0+.5)/(ref1+.5))
            out.append(float(val) if min(float(d0),float(d1)) > 1 else np.nan)
    return out


def report(label, rows):
    v=np.array(rows)
    # Pair corresponding edges within each scene and orientation.
    d=np.concatenate([v[:,0]-v[:,1],v[:,2]-v[:,3]])
    print(label,"side means L R T B",np.round(np.nanmean(v,axis=0),3),
          "near-minus-far",round(np.nanmean(d),3),"SE",
          round(np.nanstd(d,ddof=1)/np.isfinite(d).sum()**.5,3),
          "median",round(np.nanmedian(d),3),flush=True)


report("actual", [ratios(R.to_t(a)[1]*255) for a in R.targets()])
hrs=R.fit_hr()
for center in (0.,0.75,1.5):
    rows=[]
    for i,a in enumerate(hrs):
        if i%5==4: continue
        x=R.to_t(a[:a.shape[0]//8*8,:a.shape[1]//8*8])[1:2][None]*255
        k=torch.exp(-0.5*((torch.arange(-8,12,device=x.device)-center)/2.15).square());k=k/k.sum()
        x=F.conv2d(F.pad(x,(8,8,0,0),"reflect"),k.view(1,1,1,-1),stride=(1,4))
        x=F.conv2d(F.pad(x,(0,0,8,8),"reflect"),k.view(1,1,-1,1),stride=(4,1))
        rows.append(ratios(x[0,0].round()))
    report(str(center),rows)

