import numpy as np,torch,resolve as R
from torch.nn import functional as F
from pathlib import Path
dev='cuda'; t=torch.arange(24,device=dev)-11.5
nx,ny=torch.meshgrid(t,t,indexing='ij')
r=(nx.square()+ny.square()).sqrt()
s=torch.arange(-5,6,device=dev,dtype=torch.float32)
sx,sy=torch.meshgrid(s,s,indexing='ij')
rs=(sx.square()+sy.square()).sqrt()
names=[]; ws=[]; seen=set()
def push(n,w):
    w=w/w.sum()
    ident=tuple((w*1e6).round().int().flatten().tolist())
    if ident not in seen:
        seen.add(ident);names.append(n);ws.append(w)
for radius in np.arange(3.06,3.59,.05):
    for width in (.5, .8, 1., 1.3, 1.7, 2.2, 2.8):
        push('aperture_r%.2f_soft%.1f'%(radius,width),((radius+.5*width-r)/width).clamp(0,1))
def keys(x,a=-.5):
    x=x.abs()
    return ((a+2)*x**3-(a+3)*x**2+1)*(x<1)+(a*x**3-5*a*x**2+8*a*x-4*a)*((x>=1)&(x<2))
for radius in np.arange(1.8,3.95,.20):
    for edge in (0.,1.):
        disk=(rs<=radius).float() if not edge else (radius+.5-rs).clamp(0,1)
        for typ in ('area4','linear','cubic','bicAA','triAA'):
            dist=t[:,None]-s[None,:]
            if typ=='area4':v=(dist.abs()<2).float()
            elif typ=='linear':v=(1-dist.abs()).clamp_min(0)
            elif typ=='cubic':v=keys(dist,-.75)
            elif typ=='bicAA':v=keys(dist/4)
            else:v=(1-dist.abs()/4).clamp_min(0)
            push('%s_r%.2f_edge%.1f'%(typ,radius,edge),v@disk@v.T)
for width in [1.2,1.4,1.6]:
    v=keys((t[:,None]-s[None,:])/4)
    disk=(-.5*(rs/width).square()).exp()
    push('bicubic_gaussian%.1f'%width,v@disk@v.T)
for width in [1.85,1.96,2.08]:
    push('gaussian%.2f'%width,(-.5*(r/width).square()).exp())
K=len(ws);weights=torch.stack(ws)[:,None]


torch.set_grad_enabled(False)
W=64; dev='cuda'
u=torch.fft.fftfreq(W,device=dev).abs()
y,x=torch.meshgrid(u,u,indexing='ij')
r=(x*x+y*y).sqrt();theta=torch.atan2(torch.minimum(x,y),torch.maximum(x,y)+1e-10)
hann=torch.hann_window(W,device=dev);window=hann[:,None]*hann
masks=[];bins=[]
for rr in np.arange(.07,.705,.035):
    for lo,hi in [(0,.19),(.19,.38),(.38,.59),(.59,.80)]:
        mask=(r>=rr)&(r<rr+.035)&(theta>=lo)&(theta<hi)
        if mask.sum()>=5:
            masks.append(mask.float()/mask.sum());bins.append((round(rr,3),lo))
m=torch.stack(masks).flatten(1)
def moments(g):
    # g: kernels x H x W, in 8-bit units.
    stats=[]
    for z in g.split(3):
        p=z.unfold(1,W,48).unfold(2,W,48).reshape(len(z),-1,W,W)
        spec=torch.fft.fft2((p-p.mean((2,3),keepdim=True))*window).abs().square()
        bands=spec.flatten(2)@m.T
        scale=bands[:,:,(np.array(bins)[:,0]<.18)].mean(2)
        good=(scale>scale.quantile(.30,dim=1,keepdim=True))&(scale>5e3)
        log=(bands+30).log10()-scale.clamp_min(30).log10()[:,:,None]
        vec=(log*good[:,:,None]).sum(1)/good.sum(1,keepdim=True).clamp_min(1)
        stats.append(vec)
    return torch.cat(stats)
def sims(h):
    x=R.to_t(h).unsqueeze(1)*255
    out=[]
    for k in weights.split(8):
        z=F.conv2d(F.pad(x,(10,10,10,10),mode='reflect'),k,stride=4)
        g=(z.round().clamp(0,255)*torch.tensor([.299,.587,.114],device=dev)[:,None,None,None]).sum(0)
        out.append(moments(g))
    return torch.cat(out)
H=R.fit_hr(38)
A=torch.stack([sims(h) for h in H])
T=torch.cat([moments((R.to_t(im)*torch.tensor([.299,.587,.114],device=dev)[:,None,None]).sum(0,keepdim=True)*255) for im in R.targets()])
mean=A.mean(0)
delta=(A-mean[None]).reshape(-1,len(m))
cov=delta.T@delta/len(delta)

def errors(z,reference,reg):
    diff=z-reference
    return (diff*(diff@(cov+torch.eye(len(m),device=dev)*reg).inverse())).sum(1).clamp_min(0).sqrt()
def show(z,reference,reg):
    e=errors(z,reference,reg)
    print('rank',[(names[i],round(float(e[i]),3)) for i in e.argsort()[:10].tolist()],flush=True)
for reg in (.0003,.001,.003):
    show(T.mean(0),mean,reg)
for side in (0,1):
    show(T[side::2].mean(0),mean,.001)
# Prefer a directly sampled circular aperture if a more complex cascade has little advantage.
e=errors(T.mean(0),mean,.001)
winner=int(e.argmin())
direct=[i for i,n in enumerate(names) if n.startswith('aperture')]
plain=min(direct,key=lambda i:float(e[i]))
if e[plain] <= e[winner]+.17: winner=plain
print('Fit selected',names[winner],float(e[winner]),'generic split nearest',flush=True)
show(A[30:,winner].mean(0),A[:30].mean(0),.001)
w=weights[winner,0].cpu().numpy()
while len(w)>4 and np.max(abs(w[0]))<1e-10 and np.max(abs(w[-1]))<1e-10:
    w=w[1:-1,1:-1]
source = """import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    \"\"\"Filter gamma-coded RGB with the fitted aperture and decimate fourfold.\"\"\"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image = torch.as_tensor(np.ascontiguousarray(hr), device=device)
    image = image.permute(2, 0, 1).unsqueeze(0).float()
    # FIT_NAME. Rows are symmetric about the first LR center at HR (1.5, 1.5).
    weights = torch.tensor(KERNEL, dtype=torch.float32, device=device)
    pad = (weights.shape[0] - 4) // 2
    for axis in (2, 3):
        length = image.shape[axis]
        index = torch.arange(-pad, length+pad, device=device) % (2*length)
        image = image.index_select(axis, torch.minimum(index, 2*length-1-index))
    low = F.conv2d(image, weights.expand(3, 1, -1, -1), stride=4, groups=3)
    return low[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()
"""
literal='[\n'+',\n'.join('        ['+', '.join(format(float(v),'.10g') for v in row)+']' for row in w)+'\n    ]'
source=source.replace('FIT_NAME',names[winner]).replace('KERNEL',literal)
Path('work/degrade.py').write_text(source,encoding='ascii')
Path('fitted_degrade.py').write_text(source,encoding='ascii')
print('Saved fitted_degrade.py',w.shape,'sum',float(w.sum()),flush=True)
