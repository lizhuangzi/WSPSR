"""Discriminate candidate pre-JPEG resize kernels using generic scenes."""
import cv2
import numpy as np
import resolve as R
import torch
from torch import nn
from torch.nn import functional as F

cv2.setNumThreads(1)
torch.manual_seed(711)
rng = np.random.RandomState(711)
labels = ['bicubic','area','sample','unsharp','blur.45','blur.8']
def encode(a):
    return cv2.imdecode(cv2.imencode('.jpg',a[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,41])[1],1)
def transform(h):
    lr=R.bicubic(h)
    out=[lr,cv2.resize(h,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),
         cv2.resize(h,None,fx=.25,fy=.25,interpolation=cv2.INTER_CUBIC),
         cv2.addWeighted(lr,1.65,cv2.GaussianBlur(lr,(5,5),1.),-.65,0),
         cv2.GaussianBlur(lr,(5,5),.45),cv2.GaussianBlur(lr,(7,7),.8)]
    return [cv2.cvtColor(encode(v),cv2.COLOR_BGR2YCrCb)[:,:,0] for v in out]

def patches(im):
    im=torch.from_numpy(im.copy()).cuda()
    return im.unfold(0,48,24).unfold(1,48,24).reshape(-1,1,48,48)
def dataset(hr, augment):
    xs, ys = [], []
    for h in hr:
        for view in range(2 if augment else 1):
            if view:
                h=np.rot90(h)
                h=cv2.resize(h,None,fx=.83,fy=.83,interpolation=cv2.INTER_AREA)
                h=h[19:,31:]
            h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
            arr=[patches(v) for v in transform(h)]
            z=arr[0].float()
            texture=(z[:,:,:,1:]-z[:,:,:,:-1]).abs().mean((1,2,3))
            mask=texture>2
            for idx,v in enumerate(arr):
                xs.append(v[mask])
                ys.append(torch.full((int(mask.sum()),),idx,device='cuda'))
    return torch.cat(xs),torch.cat(ys)

class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        # Per-block DCT magnitudes and adjacent edge energy, with compression grid intact.
        d=torch.cos(torch.arange(8)[:,None]*(2*torch.arange(8)[None,:]+1)*np.pi/16)/2
        d[0]/=2**.5
        self.register_buffer('d',d)
        self.body=nn.Sequential(nn.Conv2d(64,96,1),nn.SiLU(),nn.Conv2d(96,96,3,padding=1),
             nn.SiLU(),nn.Conv2d(96,96,3,padding=1),nn.SiLU(),nn.AdaptiveAvgPool2d(1),
             nn.Flatten(),nn.Linear(96,len(labels)))
    def forward(self,x):
        z=x.float().squeeze(1).unfold(1,8,8).unfold(2,8,8)
        spec=(self.d@(z-128)@self.d.T).abs()
        spec=spec.clamp_min(0).log1p().flatten(3).permute(0,3,1,2)
        return self.body(spec)
hrs=R.fit_hr(40)
x,y=dataset(hrs[:32],True)
v,t=dataset(hrs[32:40],False)
target=patches(cv2.cvtColor(R.targets()[0],cv2.COLOR_RGB2YCrCb)[:,:,0])
texture=(target.float()[:,:,:,1:]-target.float()[:,:,:,:-1]).abs().mean((1,2,3))
m=Probe().cuda()
opt=torch.optim.AdamW(m.parameters(),lr=.001)
print("kernel candidates",labels,"counts",len(x),len(v),len(target),flush=True)
for step in range(1400):
    idx=torch.randint(len(y),(256,),device='cuda')
    opt.param_groups[0]['lr']=.0002+.0008*(1+np.cos(np.pi*step/1400))/2
    with torch.enable_grad():
        loss=F.cross_entropy(m(x[idx]),y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if step in (399,1399):
        out=torch.cat([m(z).softmax(1) for z in v.split(256)])
        print('validation rows by actual source',np.round(torch.stack([out[t==i].mean(0) for i in range(len(labels))]).cpu().numpy(),3))
        p=m(target).softmax(1)
        for low,high in [(2,8),(8,16),(16,64)]:
            ids=(texture>=low)&(texture<high)
            print('target',low,int(ids.sum()),p[ids].mean(0).cpu().numpy().round(3),flush=True)

