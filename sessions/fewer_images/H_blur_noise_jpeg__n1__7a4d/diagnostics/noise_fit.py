import cv2, numpy as np, torch
import torch.nn.functional as F
import resolve as R
from statistics import NormalDist
np.set_printoptions(precision=3,suppress=True,linewidth=180)
rgb=R.to_t(R.targets()[0])*255
dev=rgb.device
D=torch.cos(torch.pi/8*(torch.arange(8.,device=dev)[None]+.5)*torch.arange(8.,device=dev)[:,None])*.5
D[0]/=2**.5
def planes(v):
 y=.299*v[0]+.587*v[1]+.114*v[2]
 return torch.stack([y,(v[2]-y)/1.772+128,(v[0]-y)/1.402+128])
def blocks(x): return x.unfold(0,8,8).unfold(1,8,8)
def features(x, zone=0):
 yx=planes(x)
 out=[]
 for j in range(3):
    # 2x2 average as proxy for native chroma plane; same transfer in all simulations
    p=yx[j] if j==0 else F.avg_pool2d(yx[j,None,None],2,2)[0,0]
    b=blocks(p)
    scale=8 if j==0 else 16
    Y,X=torch.meshgrid(torch.arange(b.shape[0],device=dev)*scale,torch.arange(b.shape[1],device=dev)*scale,indexing='ij')
    mask=(Y<=32)
    if zone==1: mask=((X<16)|(X>=480))&(Y>160)&(Y<272)
    c=(D@(b-128)@D.T)[mask]
    # RMS DCT energy in frequencies (1,1),(1,2),(2,1) and normalized marginal activation
    vals=[c[:,k,l].square().mean() for k,l in [(1,1),(1,2),(2,1),(0,2),(2,0),(2,2),(3,1),(1,3)]]
    out.extend([float(torch.stack(vals[:3]).mean().sqrt()),float(torch.stack(vals[3:]).mean().sqrt())])
 return np.array(out)
def blur(x,sig):
 a=x.permute(1,2,0).cpu().numpy()
 return torch.from_numpy(cv2.GaussianBlur(a,(0,0),sig)).to(dev).permute(2,0,1)
def encode(x):
 a=x.round().clamp(0,255).byte().permute(1,2,0).cpu().numpy()
 enc=cv2.imencode('.jpg',a[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,61])[1]
 return R.to_t(cv2.imdecode(enc,1)[...,::-1].copy())*255
print('Observed DCT RMS Y, Cb, Cr',features(rgb),features(rgb,1))
smooth=blur(rgb,5)
def sample(sig,rho):
 # input sky red-channel values before clipping. The sky is nearly red-free.
 s=smooth.clone()
 s[0]=(s[0]-3.4).clamp(min=0)
 return encode(s+sig*((1-rho)**.5*torch.randn_like(s)+rho**.5*torch.randn_like(s[:1])))
for sig,rho in [(5,1),(5.5,.6),(6,.3),(6.5,.12),(7,0),(7.5,0),(8,0),(0,0)]:
 torch.manual_seed(4681)
 vals=np.mean([np.array([features(z),features(z,1)]) for z in [sample(sig,rho) for k in range(12)]],axis=0)
 print(sig,rho,vals)
# estimates by brightness from sky pixels (effective orthonormal AC sigma)
x=planes(rgb)
b=blocks(x[0])
fy=D@(b-128)@D.T
y,x=torch.meshgrid(torch.arange(b.shape[0],device=dev)*8,torch.arange(b.shape[1],device=dev)*8,indexing='ij')
mask=(y<48)|((x<16)&(y>144)&(y<304))|((x>=480)&(y>144)&(y<288))
for zone in [y<48,y>=48]:
 sel=mask&zone
 print('luma range',b.mean((-1,-2))[sel].median().item())
 for freq,q in [((1,1),9),((1,2),11),((2,1),10),((2,2),12),((0,3),12)]:
    s=fy[sel][:,freq[0],freq[1]]
    frac=float((s.abs()>q/2).float().mean())
    print(freq,len(s),q/(2*NormalDist().inv_cdf(1-frac/2)))
