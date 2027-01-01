import numpy as np, torch, cv2, resolve as R, torch.nn.functional as F
from torch import nn
np.set_printoptions(precision=3,suppress=True,linewidth=210)
rng=np.random.RandomState(930); torch.manual_seed(931)
levels=np.arange(.42,.751,.055)
families=['pre_cubic','gauss','post_cubic','pre_area','pre_triangle','pre_lanczos','pre_box_cubic']
grid=np.arange(-23,25)-.5
f=.33
def filt(fam,s):
    z=np.arange(-24,25)
    g=np.exp(-.5*(z/max(.001,s))**2);g/=g.sum()
    d=abs(grid)/4
    if fam in ('pre_cubic','post_cubic','pre_box_cubic'): base=R._cubic(d)
    if fam=='pre_area':base=(d<=.5).astype(float)
    if fam=='gauss': return np.exp(-.5*(grid/max(.1,s))**2)/np.exp(-.5*(grid/max(.1,s))**2).sum()
    if fam=='pre_triangle':base=(1-d).clip(0,1)
    if fam=='pre_lanczos':base=np.sinc(d)*np.sinc(d/3)*(d<3)
    if fam=='post_cubic':g*=z%4==0;g/=g.sum()
    if fam=='pre_box_cubic':
        g=np.clip((s*1.73+.5)-np.abs(z),0,1);g/=g.sum()
    ker=np.convolve(base,g)[24:24+len(d)]
    return ker/ker.sum()
def kernel(fam,level):
    lo,hi=.01,5.
    for _ in range(25):
        m=(lo+hi)/2
        if (filt(fam,m)*np.cos(2*np.pi*f*grid/4)).sum()>level:lo=m
        else:hi=m
    return filt(fam,(lo+hi)/2)
def down(x,k):
    k=torch.from_numpy(k.copy()).to(x.device,x.dtype)
    a=F.conv2d(x,k.view(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3)
    return F.conv2d(a,k.view(1,1,-1,1).expand(3,1,-1,1),stride=(4,1),groups=3)
def gray(x):return .299*x[:,0]+.587*x[:,1]+.114*x[:,2]
def patches(a,p=48,s=36):
    return a.unfold(1,p,s).unfold(2,p,s).reshape(-1,p,p)
def extract(h):
    img=R.to_t(h)[None]*255
    return torch.stack([patches(gray(down(img,k).round().clamp(0,255))).half() for k in kernels])
kernels=[kernel(f,l) for f in families for l in levels]
print('packing image banks',flush=True)
def bank(hrs):
    data=[];length=[]
    for h in hrs:
        d=extract(h);data.append(d);length.append(d.shape[1])
    return torch.cat(data,1),length
hr=R.fit_hr(38)
train,_=bank(hr[:30]); val,lens=bank(hr[30:])
target=[patches(gray(R.to_t(a)[None]*255),s=24).half() for a in R.targets()]
print(train.shape,flush=True)
class ID(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Sequential(nn.Conv2d(4,48,5,padding=2),nn.BatchNorm2d(48),nn.SiLU(),nn.Conv2d(48,48,3,padding=1),nn.BatchNorm2d(48),nn.SiLU())
        self.b=nn.Sequential(nn.Conv2d(48,64,4,2,1),nn.BatchNorm2d(64),nn.SiLU(),nn.Conv2d(64,64,3,padding=1),nn.BatchNorm2d(64),nn.SiLU())
        self.c=nn.Sequential(nn.Conv2d(64,80,4,2,1),nn.BatchNorm2d(80),nn.SiLU(),nn.Conv2d(80,80,3,padding=1),nn.BatchNorm2d(80),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(384,192),nn.SiLU(),nn.Linear(192,len(families)+1))
    def forward(self,x):
        p=x[:,None].float()
        av=F.avg_pool2d(F.pad(p,(3,3,3,3),mode='reflect'),7,1)
        hp=p-av; sd=hp.square().mean((2,3),keepdim=True).clamp_min(.1).sqrt()
        dx=p-torch.roll(p,1,3);dy=p-torch.roll(p,1,2)
        z=torch.cat([hp/sd, dx/sd, dy/sd,sd.log().expand_as(p)*.5],1)[:,:,3:-3,3:-3]
        a=self.a(z.contiguous(memory_format=torch.channels_last));b=self.b(a);c=self.c(b)
        v=torch.cat([v for u in (a,b,c) for v in (u.mean((2,3)),u.square().mean((2,3)))],1)
        return self.head(v)
model=ID().cuda().to(memory_format=torch.channels_last)
opt=torch.optim.AdamW(model.parameters(),lr=.001,fused=True)
for it in range(2600):
    m=torch.randint(len(kernels),(96,),device='cuda')
    ix=torch.randint(train.shape[1],(96,),device='cuda');xs=train[m,ix]
    if rng.rand()<.5:xs=xs.transpose(1,2)
    if rng.rand()<.5:xs=xs.flip([2])
    lev=m%len(levels)
    with torch.enable_grad():
        pred=model(xs)
        loss=F.cross_entropy(pred[:,:-1],m//len(levels))+.15*F.smooth_l1_loss(pred[:,-1],lev.float()-3.)
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    if it in [1400,2100]:
        for group in opt.param_groups: group['lr']*=.35
    if (it+1)%650==0: print(it+1,loss.item(),flush=True)
model.eval()
def classify(x):
    z=torch.cat([model(j) for j in x.split(128)])
    return z[:,:-1].softmax(1).mean(0).cpu().numpy(),float((z[:,-1].mean()+3)*.055+.42)
print(families)
for k,fam in enumerate(families):
    row=[];lev=[]
    for q in [1,3,5]:
        p,s=classify(val[k*len(levels)+q]);row.append(p);lev.append(s)
    print(fam,np.stack(row),lev)
for t in target: print('target',classify(t))

