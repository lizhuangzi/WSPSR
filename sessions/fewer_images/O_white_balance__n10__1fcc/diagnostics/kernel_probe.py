import numpy as np, torch, resolve as R
import torch.nn as nn
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=170)
torch.manual_seed(941)
rng=np.random.RandomState(941)
torch.backends.cudnn.allow_tf32=True
names=['cubic','box','lanczos3','gauss1.25','gauss1.6','blur+cubic','sharp+cubic','point cubic']
def kernels():
    x=torch.arange(24,device='cuda')-11.5
    def cubic(x,a=-.5):
        x=x.abs()
        return torch.where(x<1,(a+2)*x**3-(a+3)*x**2+1,torch.where(x<2,a*x**3-5*a*x**2+8*a*x-4*a,0))
    cub=cubic(x/4)
    blur=(cub*.5+cub.roll(1)*.25+cub.roll(-1)*.25)
    sh=cub*1.25-(cub.roll(4)+cub.roll(-4))*.125
    ks=[cub,(x.abs()<2).float(),torch.sinc(x/4)*torch.sinc(x/12),(-.5*(x/1.25)**2).exp(),(-.5*(x/1.6)**2).exp(),blur,sh,cubic(x,-.75)]
    return [v/v.sum() for v in ks]
def process(a):
    x=R.to_t(a)[None]
    outputs=[]
    for k in kernels():
        v=F.conv2d(F.pad(x,(10,10,0,0),mode='reflect'),k.reshape(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3)
        v=F.conv2d(F.pad(v,(0,0,10,10),mode='reflect'),k.reshape(1,1,-1,1).expand(3,1,-1,1),stride=(4,1),groups=3)
        outputs.append(v.clamp(0,1)[0].half())
    return torch.stack(outputs)
def tone(v):
    b=len(v);rand=lambda *s:torch.rand(*s,device='cuda')
    v=v.float()**(.85+rand(b,1,1,1)*.95)
    v=v+(.4*rand(b,1,1,1)-.1)*v*(1-v)*(2*v-1)
    v=v*(.87+.26*rand(b,3,1,1))
    v=(v+torch.randn_like(v)*rand(b,1,1,1)*.0015).clamp(0,1).mul(255).round()/255
    return v
def inp(x):
    y=x.mean(1,keepdim=True)
    m=F.avg_pool2d(F.pad(y,(3,3,3,3),mode='reflect'),7,1)
    sig=F.avg_pool2d(F.pad((y-m)**2,(4,4,4,4),mode='reflect'),9,1).clamp_min(.00002).sqrt()
    h=(y-m)/sig
    return torch.cat([h,(y-y.mean((2,3),True))/(y.std((2,3),keepdim=True)+.02)],1)
class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        blocks=[]
        nc=2
        for ch,stride in [(32,1),(32,1),(48,2),(48,1),(64,2),(64,1),(80,2),(80,1)]:
            blocks+=[nn.Conv2d(nc,ch,3,padding=1,stride=stride,bias=False),nn.BatchNorm2d(ch),nn.LeakyReLU(.1)]
            nc=ch
        self.f=nn.Sequential(*blocks);self.fc=nn.Linear(80,len(names))
    def forward(self,x):return self.fc(self.f(inp(x)).mean((2,3)))
def batch(data,b=80):
    ims=[];labels=[]
    for j in range(b):
        m=data[rng.randint(len(data))]
        k=rng.randint(len(names))
        _,_,h,w=m.shape
        y=rng.randint(4,h-52);x=rng.randint(4,w-52)
        v=m[k,:,y:y+48,x:x+48]
        if rng.rand()<.5:v=v.transpose(1,2)
        if rng.rand()<.5:v=v.flip([2])
        ims.append(v);labels.append(k)
    return tone(torch.stack(ims)),torch.tensor(labels,device='cuda')
def test(model,ims,synthetic=False):
    rows=[]
    for m in ims:
        p=m.unfold(1,48,32).unfold(2,48,32).reshape(3,-1,48,48).transpose(0,1)
        p=p[p.mean(1).std((1,2))>.025]
        if synthetic:p=tone(p)
        rows.append(torch.cat([model(t).softmax(1) for t in p.split(96)]).mean(0).cpu().numpy())
    return np.array(rows)
ds=[process(a) for a in R.fit_hr(40)]
model=Probe().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001)
for it in range(1800):
    x,y=batch(ds[:32])
    with torch.enable_grad():
        z=model(x);loss=F.cross_entropy(z,y)
        opt.zero_grad();loss.backward();opt.step()
    if it==1100:opt.param_groups[0]['lr']=.00035
    if it==1550:opt.param_groups[0]['lr']=.00015
    if (it+1)%450==0:print(it+1,float(loss),flush=True)
model.eval()
print(names)
print('heldout confusion',np.stack([test(model,[m[k] for m in ds[32:]],True).mean(0) for k in range(len(names))]),flush=True)
print('target probabilities',test(model,[R.to_t(a) for a in R.targets()]),flush=True)


