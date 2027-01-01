import torch, numpy as np, resolve as R
import torch.nn as nn
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=200)
rng=np.random.RandomState(2125)
torch.manual_seed(2125)
def resize(a):
    x=R.to_t(a)[None]
    z=torch.arange(16,device='cuda').sub(7.5).abs()/4
    k=torch.where(z<1,1.5*z**3-2.5*z**2+1,-.5*z**3+2.5*z**2-4*z+2)
    k=k/k.sum()
    def sample(k):
        x0=F.conv2d(F.pad(x,(6,6,0,0),mode='reflect'),k.view(1,1,1,16).expand(3,1,1,16),stride=(1,4),groups=3)
        return F.conv2d(F.pad(x0,(0,0,6,6),mode='reflect'),k.view(1,1,16,1).expand(3,1,16,1),stride=(4,1),groups=3)[0].clamp(0,1).half()
    gauss=torch.exp(-.5*((z*4)/1.55)**2);gauss/=gauss.sum()
    return torch.stack([sample(k),sample(gauss)])
def response(x,p,s): 
    v=x**p
    return v+s*v*(1-v)*(2*v-1)
anchors=torch.tensor([.10,.25,.50,.75,.90],device='cuda')[None,:,None,None]
def synth(x,param=None):
    b=len(x)
    rf=lambda *sz:torch.rand(*sz,device='cuda')
    p=.72+1.2*rf(b,1,1,1)
    s=-.65+1.50*rf(b,1,1,1)
    if param is not None:p.fill_(param[0]);s.fill_(param[1])
    gain=torch.tensor([.914,1,1.10],device='cuda')[None,:,None,None]*(.98+.04*rf(b,3,1,1))
    mix=rf(b,1,1,1)
    x=x[:,0].float()*mix+x[:,1].float()*(1-mix)
    a=response(x,p,s)*gain
    a=(a+torch.randn_like(a)*rf(b,1,1,1)*.001).clamp(0,1).mul(255).round()/255
    target=(response(anchors,p,s)-anchors)[:,:,0,0]*8
    return a,target
class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        nc=9;layers=[]
        for dim,stride in [(32,1),(32,1),(48,2),(48,1),(64,2),(64,1),(80,2),(80,1)]:
            layers.extend([nn.Conv2d(nc,dim,3,stride,1,bias=False),nn.BatchNorm2d(dim),nn.LeakyReLU(.1)])
            nc=dim
        self.body=nn.Sequential(*layers)
        self.fc=nn.Linear(nc,5)
    def forward(self,x):
        lp=F.avg_pool2d(F.pad(x,(2,2,2,2),mode='reflect'),5,1)
        hp=x-lp
        sd=F.avg_pool2d(F.pad(hp.square(),(4,4,4,4),mode='reflect'),9,1).clamp_min(1e-5).sqrt()
        feat=torch.cat([x*2-1,hp/sd,sd.clamp_min(.001).log()/3],1)
        return self.fc(self.body(feat).mean((2,3)))
def batch(m):
    xs=[]
    for j in range(72):
        a=m[rng.randint(len(m))]
        h,w=a.shape[-2:]
        y=rng.randint(3,h-51);z=rng.randint(3,w-51)
        v=a[:,:,y:y+48,z:z+48]
        if rng.rand()<.5:v=v.transpose(-1,-2)
        xs.append(v)
    return synth(torch.stack(xs))
def test(model,dataset,param=None):
    allrows=[]
    for a in dataset:
        if param is not None:
            patches=a.unfold(2,48,40).unfold(3,48,40).reshape(2,3,-1,48,48).permute(2,0,1,3,4)
            v=synth(patches,param)[0]
        else:v=a.unfold(1,48,40).unfold(2,48,40).reshape(3,-1,48,48).transpose(0,1)
        z=torch.cat([model(k) for k in v.split(96)])
        allrows.append((z.mean(0)/8+anchors.flatten()).cpu().numpy())
    return np.stack(allrows)
a=[resize(h) for h in R.fit_hr(40)]
net=Probe().cuda()
opt=torch.optim.AdamW(net.parameters(),lr=.001)
for i in range(2400):
    x,t=batch(a[:32])
    with torch.enable_grad():
        y=net(x)
        loss=F.smooth_l1_loss(y,t,beta=.20)
        opt.zero_grad();loss.backward();opt.step()
    if i==1600:opt.param_groups[0]['lr']=.00035
    if i==2100:opt.param_groups[0]['lr']=.00012
net.eval()
for p,s in [(1.,0),(1.2,0),(1.35,.16),(1.55,0),(1.75,0),(1.,.65),(1.35,.7)]:
    v=test(net,a[32:],(p,s))
    print((p,s),'actual',response(anchors,p,s).flatten().cpu().numpy(),'estimated',v.mean(0),'scatter',v.std(0))
v=test(net,[R.to_t(t) for t in R.targets()])
print('real',v,'avg',v.mean(0))

