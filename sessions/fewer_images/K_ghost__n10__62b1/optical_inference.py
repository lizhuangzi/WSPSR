"""Calibrate a blind optical estimate on unpaired generic crops and test on targets."""
import torch, numpy as np, resolve as R
import torch.nn.functional as F
from torch import nn
np.set_printoptions(suppress=True,precision=3,linewidth=180)
torch.manual_seed(534);rng=np.random.RandomState(535)
torch.set_num_threads(1)
dev='cuda'
P=40; S=P*4+16; B=72
def crops(ims,n,s,augment):
    z=[]
    for im in ims:
        a=R.to_t(im);a=.299*a[0]+.587*a[1]+.114*a[2]
        rows=[]
        for _ in range(n):
            if augment and rng.randint(2):a=a.T
            y=rng.randint(a.shape[0]-s);x=rng.randint(a.shape[1]-s)
            p=a[y:y+s,x:x+s]
            if augment and rng.randint(2):p=p.flip([0])
            if augment and rng.randint(2):p=p.flip([1])
            rows.append((p*255).round().byte())
        z.append(torch.stack(rows))
    return torch.stack(z)
h=R.fit_hr(38);train=crops(h[:30],200,S,True).flatten(0,1);hold=crops(h[30:],180,S,True)
t=crops(R.targets(),260,P,False).float()/255
v=torch.arange(-8,9,device=dev)
Y,X=torch.meshgrid(v,v,indexing='ij')
# Unknown separation, weaker share, widths of both spots, within-spot correlation.
mid=torch.tensor([4.4,3.7,.275,1.,.9,.38],device=dev)
span=torch.tensor([1.5,1.35,.15,.65,.62,.5],device=dev)
def sim(hr,p):
    p=p[:, :,None,None]
    dx,dy,w,s1,s2,r=p.unbind(1)
    yy=(torch.rand_like(dx)-.5);xx=(torch.rand_like(dx)-.5)
    def lobe(x,y,b,c):
        u=(X-x)/b;v=(Y-y)/b
        k=torch.exp(-.5*(u*u+v*v-2*c*u*v)/(1-c*c))
        return k/k.sum((1,2),keepdim=True)
    k=(1-w)*lobe(xx,yy,s1,r)+w*lobe(xx+dx,yy+dy,s2,r*.62)
    return F.conv2d(hr.float()[None]/255,k[:,None],stride=4,groups=len(hr))[0][:,:P,:P]
class Optics(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[];ch=4
        for out,stride in [(48,1),(48,1),(64,2),(64,1),(96,2),(96,1)]:
            layers+=[nn.Conv2d(ch,out,3,stride,1),nn.GroupNorm(8,out),nn.SiLU()];ch=out
        self.layers=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.Linear(192,128),nn.SiLU(),nn.Linear(128,6))
    def forward(self,p):
        x=p[:,None]
        b=F.avg_pool2d(F.pad(x,[2]*4,mode='reflect'),5,1)
        d=x-b
        v=(d.square().mean((2,3),keepdim=True)+.000004).sqrt()
        f=torch.cat([d,x-x.roll(1,2),x-x.roll(1,3),x-x.roll((1,1),(2,3))],1)/v
        z=self.layers(torch.asinh(f[:,:,2:-2,2:-2]))
        return self.head(torch.cat([z.mean((2,3)),z.square().mean((2,3)).sqrt()],1))
net=Optics().cuda().to(memory_format=torch.channels_last)
opt=torch.optim.AdamW(net.parameters(),lr=.00065)
with torch.enable_grad():
    for i in range(3500):
        u=torch.rand(B,6,device=dev)*2-1
        p=mid+span*u
        x=sim(train[torch.randint(len(train),(B,),device=dev)],p)
        x=(x*255).round()/255.
        pred=net(x)
        loss=(pred-u).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if i==2500:opt.param_groups[0]['lr']=.00025
        if i%1000==999:print('estimator',i+1,float(loss),flush=True)
def predict_real(batch):
    return torch.cat([net(v) for v in batch.split(B)]).mean(0)
def predict_sim(batch,u):
    vals=[]
    for a in batch.split(B):
        x=sim(a,(mid+u*span)[None,:].expand(len(a),-1))
        vals.append(net((x*255).round()/255))
    return torch.cat(vals).mean(0)
# Locally linear calibration: synthetic response to controlled one-coordinate changes.
sims=[]; offsets=[torch.zeros(6,device=dev)]
for j in range(6):
    for sg in [-1.,1.]:
        d=torch.zeros(6,device=dev);d[j]=.6*sg;offsets.append(d)
for u in offsets:
    sims.append(torch.stack([predict_sim(a,u) for a in hold]))
z=torch.stack(sims);unity=z[0].mean(0)
jac=(z[2::2].mean(1)-z[1::2].mean(1)).T/1.2
print('calibration singular values',torch.linalg.svdvals(jac).cpu().numpy())
reg=.022
inv=torch.linalg.solve(jac.T@jac+reg*torch.eye(6,device=dev),jac.T)
def infer(p):return mid+(p-unity)@inv.T*span
print('center image estimates',infer(z[0]).cpu().numpy(),'true',mid.cpu().numpy())
real=torch.stack([predict_real(a) for a in t])
print('actual estimates dx dy weight sigma1 sigma2 rho',infer(real).cpu().numpy(),'mean',infer(real.mean(0)).cpu().numpy())

