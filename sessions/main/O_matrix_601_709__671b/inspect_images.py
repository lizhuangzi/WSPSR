import resolve as R
import numpy as np
import torch
from pathlib import Path
net=R.load()
Path('submission').mkdir(exist_ok=True)
if not Path('submission/edited.pt').exists():
    R.save(net,'submission/edited.pt')
ts=R.targets()
print('sizes', [a.shape[:2] for a in ts], flush=True)
R.compare(R.bicubic, 25)
for i,a in enumerate(ts):
    x=R.to_t(a)
    counts=torch.stack([torch.bincount((c*255).round().long().flatten(),minlength=256) for c in x])
    print(i, 'range', [(int(c.min()*255),int(c.max()*255)) for c in x], 'missing', [torch.where(c==0)[0].tolist()[:60] for c in counts] if i<3 else (counts==0).sum(1).tolist(), flush=True)
print('gpu', torch.cuda.get_device_name(), flush=True)
