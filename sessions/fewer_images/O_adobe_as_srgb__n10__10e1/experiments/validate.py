import sys
sys.path.insert(0,'work')
from degrade import degrade
import cv2, numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=180)
hrs=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()[38:]]
ts=R.targets()
net=R.load().to(memory_format=torch.channels_last)
def model(x):
    return net(x.contiguous(memory_format=torch.channels_last))
def collect(h):
    b=R.bicubic(h); m=degrade(h)
    # Four large windows stratified across the image, with symmetric margins.
    H,W=b.shape[:2]
    pairs=[]
    for j,i in ((.23,.24),(.25,.74),(.75,.26),(.72,.72)):
        u=min(max(0,int(H*j)-56),H-112);v=min(max(0,int(W*i)-56),W-112)
        pairs.append((R.to_t(h[4*u:4*(u+112),4*v:4*(v+112)]),R.to_t(m[u:u+112,v:v+112]),R.to_t(b[u:u+112,v:v+112])))
    return [torch.stack(x) for x in zip(*pairs)]
data=[collect(h) for h in hrs]
def img_db(s,h):
    w=s.new_tensor([65.481,128.553,24.966])[None,:,None,None]
    e=(((s.clamp(0,1)*255).round()/255-h)*w).sum(1)
    return (-10*(e[:,20:-20,20:-20].square().mean()/255**2).log10()).item()
def score():
    out=[]
    for h,m,b in data: out.append([img_db(model(x),h) for x in (m,b)])
    return np.array(out)
def actual():
    out=[]
    for a in ts:
        h,w=a.shape[:2]; a=a[h//2-80:h//2+80,w//2-80:w//2+80]
        x=R.to_t(a)
        sr=model(x[None])[0]
        back=R.to_t(degrade(R.to_img(sr)))
        lum=lambda v: (.299*v[0]+.587*v[1]+.114*v[2])[6:-6,6:-6]*255
        residual=lum(back-x)
        intensity=lum(sr)
        hf=intensity[1:-1,1:-1]-F.avg_pool2d(intensity[None,None],3,stride=1)[0,0]
        out.append([residual.square().mean().sqrt().item(),hf.abs().mean().item(),residual.mean().item()])
    return np.array(out)
base=score(); a=actual()
net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
edit=score(); b=actual()
print('baseline and edited [model,clean] per held-out image', np.c_[base,edit], 'mean',base.mean(0),edit.mean(0))
print('deltas',edit-base,'mean', (edit-base).mean(0),'median', np.median(edit-base,0))
print('target baseline then edited [cycle Y RMSE, HR mean absolute highpass, cycle signed Y mean]', np.c_[a,b], 'means',a.mean(0),b.mean(0))

