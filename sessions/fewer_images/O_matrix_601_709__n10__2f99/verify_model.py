import numpy as np
import torch
import resolve as R
from degrade import degrade
for shape in [(8,8),(8,24),(32,8),(32,40)]:
    img=np.full((*shape,3),[7,119,242],dtype=np.uint8)
    small=degrade(img)
    assert small.shape==(*[n//4 for n in shape],3) and small.dtype==np.uint8
    assert (small==[7,119,242]).all()
hr=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for i,h in enumerate(R.fit_hr()) if i%4!=3]
imgs=[degrade(h) for h in hr]
assert np.array_equal(degrade(hr[5]),imgs[5])
profiles=[R.profile(z) for z in (R.targets(),imgs,[R.bicubic(h) for h in hr])]
scores=[[],[]]
for k in profiles[0]:
    t,m,b=[p[k] for p in profiles]
    z=lambda a:(a.mean()-t.mean())/(t.var(ddof=1)/len(t)+a.var(ddof=1)/len(a)+1e-12)**.5
    for s,a in zip(scores,(m,b)):s.append(abs(z(a)))
    print(k, np.round([t.mean(),m.mean(),b.mean(),z(m),z(b)],3))
print('mean absolute z',np.mean(scores,axis=1).round(3))

# Remove the superseded checkpoint and preview produced in the preliminary run.
import os
for name in ("work/latest.pt", "work/adapt_progress.json", "work/targets_small.jpg"):
    if os.path.isfile(name):
        os.remove(name)
