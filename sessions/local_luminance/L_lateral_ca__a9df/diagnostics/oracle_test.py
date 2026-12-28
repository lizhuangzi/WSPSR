"""Estimate unwarped bicubic RGB from a full source image for training supervision."""
import torch
import torch.nn.functional as F


def rectify(x, penalty=.012, steps=28):
    c,h,w=x.shape
    yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=x.device),
                         torch.linspace(-1,1,w,device=x.device),indexing='ij')
    grid=torch.stack([xx,yy],-1)[None]
    scales=x.new_tensor([.988,1,1.012])[:,None,None,None]
    k=torch.arange(-2,3,device=x.device)
    k=torch.exp(-.5*(k/.51).square())
    k=k/k.sum()
    filt=(k[:,None]*k[None,:]).expand(3,1,5,5).contiguous()
    def forward(v):
        a=F.conv2d(F.pad(v[None],(2,2,2,2),'replicate'),filt,groups=3)
        return F.grid_sample(a.transpose(0,1),grid*scales,align_corners=True,padding_mode='reflection')[:,0]
    with torch.enable_grad():
        dummy=torch.zeros_like(x).requires_grad_()
        z=forward(dummy)
    def adjoint(v):
        return torch.autograd.grad(z,dummy,v,retain_graph=True)[0]
    def regularization(v):
        # Gradients of chroma are usually smaller than gradients of intensity.
        chroma=torch.stack([v[0]-v[1],v[2]-v[1]])[None]
        pad=F.pad(chroma,(1,1,1,1),'replicate')
        lap=4*chroma-pad[:,:,:-2,1:-1]-pad[:,:,2:,1:-1]-pad[:,:,1:-1,:-2]-pad[:,:,1:-1,2:]
        r,b=lap[0]
        return penalty*torch.stack([r,-r-b,b])+.0003*v
    # Conjugate gradients for the normal equations of the linear sensor.
    v=F.grid_sample(x[:,None],grid/scales,align_corners=True,mode='bicubic',padding_mode='reflection')[:,0]
    residual=adjoint(x-forward(v))-regularization(v)
    direction=residual.clone()
    ss=residual.square().sum()
    for _ in range(steps):
        product=adjoint(forward(direction))+regularization(direction)
        alpha=ss/(direction*product).sum().clamp(min=1.e-15)
        v=v+alpha*direction
        residual=residual-alpha*product
        ss_new=residual.square().sum()
        direction=residual+(ss_new/ss.clamp(min=1.e-15))*direction
        ss=ss_new
    return v.clamp(0,1)


import numpy as np, resolve as R
from degrade import degrade
np.set_printoptions(precision=5,suppress=True)
def calibration(ims):
    results=[]
    for im in ims:
        x=R.to_t(im)[None]
        h,w=x.shape[-2:]
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device='cuda'),torch.linspace(-1,1,w,device='cuda'),indexing='ij')
        grid=torch.stack([xx,yy],-1)[None]
        hp=lambda t:t-F.avg_pool2d(F.pad(t,(2,2,2,2),'reflect'),5,1)
        patch=lambda z:z.unfold(2,16,16).unfold(3,16,16).reshape(-1,256)
        result=[]
        for c,s in [(0,-1),(2,1)]:
            y=patch(hp(x[:,c:c+1]))
            get=lambda mag:patch(hp(F.grid_sample(x[:,1:2],grid*(1+s*mag),align_corners=True,padding_mode='reflection')))
            p=get(.012)
            mask=(F.cosine_similarity(y,p,dim=1)>.9)&(p.std(1)>.014)
            if mask.sum()<4:
                result.append(np.nan);continue
            mags=np.linspace(.011,.0126,17)
            corr=np.array([float(F.cosine_similarity(y[mask],get(v)[mask],dim=1).mean()) for v in mags])
            j=np.argmax(corr)
            if 0<j<len(mags)-1:
                off=.5*(corr[j-1]-corr[j+1])/(corr[j-1]+corr[j+1]-2*corr[j]+1e-12)
            else:off=0
            result.append(mags[j]+off*.0001)
        results.append(result)
    print('scale medians & quartiles',np.nanquantile(results,[.25,.5,.75],axis=0))
for label,ims in [('real',R.targets()),('model',[degrade(h) for h in R.fit_hr(25)])]:
    print(label);calibration(ims)
net=R.load().to(memory_format=torch.channels_last)
scores=[]
for h in R.fit_hr()[40:]:
    h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
    obs=R.to_t(degrade(h)); gt=R.to_t(h)
    row=[]
    for reg in [.002,.012,.045]:
        x=rectify(obs,reg,steps=32)
        with torch.autocast('cuda',dtype=torch.float16):
            y=net(x[None].contiguous(memory_format=torch.channels_last))[0].float()
        row.append(R.psnr_y(y,gt))
    scores.append(row)
print('oracle heldout PSNR',np.round(scores,3),'means',np.mean(scores,axis=0))

