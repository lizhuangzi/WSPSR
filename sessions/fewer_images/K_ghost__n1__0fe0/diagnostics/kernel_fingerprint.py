import numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=160)
names=['narrow Gaussian','area','submitted','Gaussian 1.35','area+blur 1.0','cubic']
axis=torch.arange(20,device='cuda')-7.5
y,x=torch.meshgrid(axis,axis,indexing='ij')
def base(name,x,y):
 if name in ['narrow Gaussian','Gaussian 1.35']:
    s=1 if name=='narrow Gaussian' else 1.35
    return torch.exp(-.5*(x*x+y*y)/s**2)
 if name=='area':
    return ((x.abs()<2)&(y.abs()<2)).float()
 if name=='submitted':
    def k(t):
        return .84*(t.abs()<2)+.08*((t+1).abs()<2)+.08*((t-1).abs()<2)
    return k(x)*k(y)
 if name=='area+blur 1.0':
    def w(t):return .5*(torch.erf((t+2)/2**.5)-torch.erf((t-2)/2**.5))
    return w(x)*w(y)
 def w(t):
    z=t.abs()/4
    return torch.where(z<1,1.5*z**3-2.5*z**2+1,torch.where(z<2,-.5*z**3+2.5*z**2-4*z+2,0))
 return w(x)*w(y)
ks=[]
for name in names:
 a,b=base(name,x,y),base(name,x-5,y-3)
 ks.append(.7*a/a.sum()+.3*b/b.sum())
K=torch.stack(ks)[:,None]
n=32
freq=torch.fft.fftfreq(n,device='cuda')
fy,fx=torch.meshgrid(freq,freq,indexing='ij')
rad=(fx.square()+fy.square()).sqrt()
ang=torch.atan2(fy,fx)
# Binned angular and radial spectra and measures of HR aliasing on slanted edges.
bins=[]; coords=[]
for ir,r in enumerate([.09,.15,.21,.27,.33,.39,.45,.51,.57,.63]):
 for it,t in enumerate(np.arange(0,np.pi,np.pi/8)):
    m=(rad>=r)&(rad<r+.06)&((ang-t).sin().abs()<np.sin(np.pi/14))
    if m.sum()>=2:
        bins.append(m.float().flatten()/m.sum())
        coords.append((ir,it))
weights=torch.stack(bins)
win=torch.hann_window(n,device='cuda')
def feats(q):
 a=q.unfold(-2,n,16).unfold(-2,n,16).reshape(-1,n,n)
 std=a.std((-1,-2))
 a=a[std>7.]
 if a.shape[0]==0:return None
 p=torch.fft.fft2((a-a.mean((-1,-2),keepdim=True))*win[:,None]*win[None,:]).abs().square().flatten(1)
 bands=(p@weights.T+1.e-8).log10()
 bands-=bands[:,:8].mean(1,keepdim=True).clone()
 # Group summaries reduce sensitivity to the number of textured patches in the sky.
 return bands
def mono(a):
 return (R.to_t(a)*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)*255
torch.manual_seed(2)
allstats=[]
for i,h in enumerate(R.fit_hr(40)):
 vals=[]
 for rot in range(4):
    z=mono(np.ascontiguousarray(np.rot90(h,rot)))[None,None]
    lr=F.conv2d(F.pad(z,(6,10,6,10),mode='reflect'),K,stride=4)
    group=[]
    for j in range(len(names)):
        f=feats(lr[0,j])
        if f is None:break
        group.append(f)
    if len(group)==len(names):vals.append(group)
 allstats.append(vals)
tar=feats(mono(R.targets()[0]))
def describe(f):
 return torch.cat([f.quantile(k,dim=0) for k in [.25,.50,.75]])
# LDA with scene-level held-out checks. Rotation augments nuisance scene direction.
D=[];labels=[];idx=[]
for i,items in enumerate(allstats):
 for group in items:
    for j,f in enumerate(group):
        D.append(describe(f));labels.append(j);idx.append(i)
D=torch.stack(D)
labels=torch.tensor(labels,device='cuda');idx=torch.tensor(idx,device='cuda')
def run(D,t,mask,tag):
 D=D[:,mask];t=t[mask]
 train=idx<30
 mu=torch.stack([D[train&(labels==j)].mean(0) for j in range(len(names))])
 residual=(D-mu[labels])[train]
 cov=residual.T@residual/len(residual)
 for ridge in [.02,.12]:
    prec=torch.linalg.inv(cov+torch.eye(len(t),device='cuda')*cov.diag().mean()*ridge)
    def score(v):
        err=v[:,None,:]-mu
        return ((err@prec)*err).sum(-1)
    cv=score(D[~train]).argmin(1)
    confusion=torch.stack([torch.bincount(cv[labels[~train]==j],minlength=len(names)) for j in range(len(names))])
    print(tag,'ridge',ridge,'cv n',confusion.tolist(),'target distances',(score(t[None])[0]/len(t)).cpu().numpy())
dim=len(coords)
mask=torch.ones(dim*3,device='cuda',dtype=torch.bool)
run(D,describe(tar),mask,'spectra')
# Angular contrast only removes most dependence on native optical sharpness.
def relative(v):
 z=v.clone().reshape(-1,3,dim)
 for i in range(10):
    ids=[k for k,t in enumerate(coords) if t[0]==i]
    if ids:z[:,:,ids]-=z[:,:,ids].mean(-1,keepdim=True)
 return z.reshape_as(v)
run(relative(D),relative(describe(tar)[None])[0],mask,'angular')

