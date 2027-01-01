import sys
sys.path.insert(0,'work')
from degrade import degrade
import numpy as np, torch, resolve as R
net=R.load().to(memory_format=torch.channels_last)
net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
def trans(x,k,back=False):
    flip=[d for b,d in [(2,-2),(4,-1)] if k&b]
    if back and flip:x=x.flip(flip)
    if k&1:x=x.transpose(-2,-1)
    if not back and flip:x=x.flip(flip)
    return x
def ensemble(x):
    pred=[]
    for k in range(8):
        y=net(trans(x,k).contiguous(memory_format=torch.channels_last))
        pred.append(trans(y,k,True))
    return pred[0],torch.stack(pred).mean(0)
rows=[]
for h in R.fit_hr()[38:]:
    ph,pw=h.shape[0]//8*4,h.shape[1]//8*4
    h=np.ascontiguousarray(h[ph-224:ph+224,pw-224:pw+224])
    y=R.to_t(h)
    row=[]
    for lr in [degrade(h),R.bicubic(h)]:
        a,b=ensemble(R.to_t(lr)[None])
        row.append(R.psnr_y(b[0],y,20)-R.psnr_y(a[0],y,20))
    rows.append(row)
print('D4 ensemble minus one pass, by image',np.array(rows),'mean',np.mean(rows,0),flush=True)

