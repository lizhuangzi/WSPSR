import math, torch, numpy as np, resolve as R
from torch import nn
import torch.nn.functional as F
torch.manual_seed(163);rng=np.random.RandomState(163)
torch.backends.cudnn.allow_tf32=True
torch.set_num_threads(1)
np.set_printoptions(precision=2,suppress=True,linewidth=160)
S=160; W=56; T=36; N=12; B=96
classes=torch.arange(-2.5,3.01,.5,device='cuda'); K=len(classes)
def pool(ims,n):
    imgs=[]
    for im in ims:
        a=R.to_t(im)
        z=.299*a[0]+.587*a[1]+.114*a[2]
        for j in range(n):
            if j%2:z=z.T
            y=rng.randint(z.shape[0]-S);x=rng.randint(z.shape[1]-W)
            p=z[y:y+S,x:x+W]
            if rng.rand()<.5:p=p.flip([0])
            if rng.rand()<.5:p=p.flip([1])
            imgs.append((p*255).round().byte())
    return torch.stack(imgs)
hs=R.fit_hr(38);bank=pool(hs[:32],220);test=pool(hs[32:],180)
grid=torch.arange(-11,12,device='cuda')
yy,xx=torch.meshgrid(grid,grid,indexing='ij')
def synth(patches,side,cl,mode):
    b=len(patches);dev=patches.device
    def sample(lo,hi):return torch.rand(b,1,1,device=dev)*(hi-lo)+lo
    pos=classes[cl][:,None,None]+sample(-.24,.24)
    sg=1 if side%2==0 else -1
    cx=pos if sg==1 else 3-pos
    dx=sample(4.1,5.) if side<2 else sample(3.15,4.15)
    dy=sample(3.15,4.15) if side<2 else sample(4.1,5.)
    def kern(x0,y0,sx,sy,c):
        u=(xx-x0)/sx;v=(yy-y0)/sy
        v=(-.5*(u*u+v*v-2*c*u*v)/(1-c*c)).exp()
        return v/v.sum((-2,-1),keepdim=True)
    wt=sample(.22,.33)
    k=(1-wt)*kern(cx,0,sample(.8,1.4),sample(.8,1.4),sg*sample(0,.75))+wt*kern(cx+sg*dx,dy,sample(.45,1.15),sample(.45,1.15),sg*sample(0,.6))
    x=F.pad(patches.float().unsqueeze(0),(11,11,11,11),mode=mode)
    out=F.conv2d(x,k[:,None],stride=4,groups=b)[0,:,2:2+T,:N].round()/255.
    return out
def features(p):
    dx=p[:,:,1:]-p[:,:,:-1];dy=p[:,1:]-p[:,:-1]
    scale=.007+(dx[:,2:-2,2:].abs().mean((1,2))+dy[:,2:-2,2:].abs().mean((1,2)))/2
    # Normalize local gradient magnitudes using interior pixels only.
    feats=[dx[:,1:-1,:8],dy[:,1:,:8],dy[:,:-1,:8],p[:,1:-1,:8]-p[:,1:-1,2:10]]
    v=torch.cat(feats,2)/scale[:,None,None]
    return torch.asinh(v).transpose(1,2)
class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Conv1d(32,96,3)
        self.body=nn.Sequential(nn.Conv1d(96,96,3),nn.GroupNorm(8,96),nn.SiLU(),nn.Conv1d(96,96,3),nn.SiLU())
        self.fc=nn.Sequential(nn.Linear(192,128),nn.SiLU(),nn.Linear(128,4*2*K))
    def forward(self,p,side):
        a=F.silu(self.first(features(p)))
        f=self.body(a)
        z=self.fc(torch.cat([f.mean(2),f.square().mean(2).clamp_min(1e-7).sqrt()],1))
        return z.reshape(len(p),4,2*K)[:,side]
net=Predictor().cuda()
opt=torch.optim.AdamW(net.parameters(),lr=.0008)
with torch.enable_grad():
    for i in range(2600):
        side=int(rng.randint(4));mode=int(rng.randint(2))
        cls=torch.randint(K,(B,),device='cuda')
        # Both padding alternatives in the same training batch
        data=bank[torch.randint(len(bank),(B,),device='cuda')]
        a=torch.cat([synth(data[:B//2],side,cls[:B//2],'reflect'),synth(data[B//2:],side,cls[B//2:],'replicate')])
        label=cls.clone();label[B//2:]+=K
        pred=net(a,side)
        loss=F.cross_entropy(pred,label)
        opt.zero_grad();loss.backward();opt.step()
        if i==1899:opt.param_groups[0]['lr']=.00025
def scores(p,side):
    return net(p,side).log_softmax(1).mean(0).reshape(2,-1)
for mode in ['reflect','replicate']:
    for pos in [-1.,0.,1.]:
        res=[]
        for side in range(4):
            a=synth(test[:256],side,torch.full((256,),int((pos+2.5)*2),device='cuda'),mode)
            res.append(scores(a,side))
        z=torch.stack(res).reshape(2,2,2,-1).mean(1)
        print('calibrated',mode,pos,'best guesses',[np.unravel_index(v.cpu().numpy().argmax(),v.shape) for v in z])
real=[]
for im in R.targets():
    a=R.to_t(im);a=.299*a[0]+.587*a[1]+.114*a[2]
    row=[]
    for side,x in enumerate([a,a.flip([1]),a.T,a.T.flip([1])]):
        patches=x[3:-3,:N].unfold(0,T,T//2).transpose(1,2)
        row.append(scores(patches,side))
    real.append(torch.stack(row))
z=torch.stack(real).mean(0)
for side,v in enumerate(z):
    print('real side',side,'relative log scores',(v-v.max()).cpu().numpy())
for i,u in enumerate(real):
    print('image',i,'xy best',[(int(v.argmax())//K, float(classes[int(v.argmax())%K])) for v in u.reshape(2,2,2,K).mean(1)])

