"""Supervised synthetic blur probe, evaluated on scenes held out from the probe and SR fit."""
import torch, numpy as np
import torch.nn as nn
import torch.nn.functional as F
import resolve as R
from degrade import degrade
torch.set_grad_enabled(True)
torch.backends.cudnn.allow_tf32=True
torch.manual_seed(812)
rs=np.random.RandomState(32)
S=40
D=16
np.set_printoptions(precision=3,suppress=True,linewidth=140)
def make_kernel(family,major,minor,ang):
    c=np.arange(D)-7.5
    x,y=np.meshgrid(c,c);t=ang*np.pi/180
    def gauss(x,y,a,b):
        u=x*np.cos(t)+y*np.sin(t);v=y*np.cos(t)-x*np.sin(t)
        k=np.exp(-.5*((u/a)**2+(v/b)**2));return k/k.sum()
    if family=='g':k=gauss(x,y,major,minor)
    elif family=='b':
        def cub(z):
            a=np.abs(z/4)
            return np.where(a<=1,(1.5*a-2.5)*a*a+1,np.where(a<2,((-.5*a+2.5)*a-4)*a+2,0))
        k=cub(x)*cub(y);k=k/k.sum()
        if major>0:
            import cv2
            ax=np.arange(-6,7);xx,yy=np.meshgrid(ax,ax)
            blur=gauss(xx,yy,max(.13,major),max(.13,minor))
            k=cv2.filter2D(k,-1,blur,borderType=cv2.BORDER_CONSTANT)
    else:
        # Uniform four-by-four pixel integration preceded by optical blur
        import cv2
        k=((abs(x)<2)&(abs(y)<2)).astype(float)/16
        ax=np.arange(-6,7);xx,yy=np.meshgrid(ax,ax)
        k=cv2.filter2D(k,-1,gauss(xx,yy,max(.13,major),max(.13,minor)),borderType=cv2.BORDER_CONSTANT)
    k=k/k.sum()
    labels=[]
    for freq in [.25,.45]:
        for theta in np.deg2rad([0,45,90,135]):
            labels.append(abs((k*np.exp(-2j*np.pi*freq*(x*np.cos(theta)+y*np.sin(theta))/4)).sum()))
    return k,np.array(labels)
specs=[('g',2.25,1.30,21),('g',2.25,1.68,18),('b',0.,0.,0),('b',1.65,.60,21),('g',1.8,1.12,21),('g',2.5,1.54,21)]
for i in range(1400):
    typ=rs.choice(['g','g','g','b','a'])
    lo,hi=(.80,2.85) if typ=='g' else (.15,2.6)
    a,b=np.sort(rs.uniform(lo,hi,2))
    specs.append((typ,b,a,rs.uniform(0,180)))
ks,labels=zip(*(make_kernel(*spec) for spec in specs))
K=torch.tensor(np.stack(ks),device='cuda',dtype=torch.float32)[:,None]
L=torch.tensor(np.stack(labels),device='cuda',dtype=torch.float32)
def lum(a):
    z=R.to_t(a)
    return (z*z.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
ims=[(lum(h)*255).round().byte() for h in R.fit_hr()]
class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(3,40,5,padding=2),nn.LeakyReLU(.15),nn.Conv2d(40,48,3,padding=1),nn.LeakyReLU(.15),nn.AvgPool2d(2),nn.Conv2d(48,64,3,padding=1),nn.LeakyReLU(.15),nn.Conv2d(64,64,3,padding=1),nn.LeakyReLU(.15),nn.AvgPool2d(2),nn.Conv2d(64,80,3,padding=1),nn.LeakyReLU(.15))
        self.out=nn.Sequential(nn.Linear(160,96),nn.LeakyReLU(.15),nn.Linear(96,8))
    def forward(self,z):
        z=z-z.mean((2,3),keepdim=True)
        z=z/z.square().mean((2,3),keepdim=True).add(2.e-4).sqrt()
        dx=(z-z.roll(1,2))*3;dy=(z-z.roll(1,3))*3
        f=self.features(torch.cat([z,dx,dy],1).contiguous(memory_format=torch.channels_last))
        h=f[:,:,1:-1,1:-1]
        return self.out(torch.cat([h.mean((2,3)),h.square().mean((2,3)).clamp_min(1e-8).sqrt()],1)).sigmoid()
def sample(n,indices,fixed=None,aug=False):
    side=(S-1)*4+D
    patches=[]
    for j in range(n):
        z=ims[indices[rs.randint(len(indices))]]
        i=rs.randint(z.shape[0]-side+1);x=rs.randint(z.shape[1]-side+1)
        h=z[i:i+side,x:x+side]
        if aug:
            if rs.rand()<.5:h=h.T
            if rs.rand()<.5:h=h.flip((0,))
        patches.append(h)
    t=torch.stack(patches).float()[None]/255
    idx=torch.randint(len(specs),(n,),device='cuda') if fixed is None else torch.full((n,),fixed,device='cuda')
    z=F.conv2d(t,K[idx],stride=4,groups=n).transpose(1,0)
    std=torch.rand(n,1,1,1,device='cuda')*.006
    z=(z+std*torch.randn_like(z)).clamp(0,1).mul(255).round()/255
    return z,L[idx]
def select(z):
    return (z.std((1,2,3))>.045)&(z.diff(dim=3).abs().mean((1,2,3))>.008)
probe=Probe().cuda().to(memory_format=torch.channels_last)
opt=torch.optim.AdamW(probe.parameters(),lr=.001,weight_decay=1e-4)
for i in range(3000):
    z,lab=sample(48,range(36),aug=True)
    pred=probe(z)
    mask=select(z)
    loss=(pred[mask]-lab[mask]).square().mean()
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    if i==1799:opt.param_groups[0]['lr']=.0004
    if i==2499:opt.param_groups[0]['lr']=.00016
    if i%1000==999: print('iter',i+1,float(loss),flush=True)
torch.set_grad_enabled(False)
for f,s in enumerate(specs[:6]):
    per=[]
    for index in range(36,50):
        z,_=sample(72,[index],f)
        ok=select(z)
        if ok.any(): per.append(probe(z[ok]).median(0).values.cpu().numpy())
    print('probe',s,'truth',labels[f],'predicted median',np.median(per,0),'10-90 tail at .45',np.percentile(np.array(per)[:,4:],[10,90],axis=0),flush=True)
def real(a):
    z=F.unfold(lum(a)[None,None],S,stride=10)[0].T.reshape(-1,1,S,S)
    m=select(z)
    preds=probe(z[m]).detach().cpu().numpy()
    print('real windows',len(preds),np.percentile(preds,[15,50,85],axis=0))
t=R.targets()[0];real(t)
real(degrade(t[:t.shape[0]//8*8,:t.shape[1]//8*8]))

