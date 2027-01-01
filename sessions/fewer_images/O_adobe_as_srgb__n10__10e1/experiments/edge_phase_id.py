import numpy as np, torch, torch.nn.functional as F, resolve as R
from torch import nn
np.set_printoptions(precision=3,suppress=True,linewidth=190)
rng=np.random.RandomState(240);torch.manual_seed(240)
# Fit an estimator of normal-direction sampling position at a true boundary.
# Different boundary modes share weights; use side differences for phase.
offsets=np.arange(0,3.01,.5)
def matrix(d,mode):
    taps=np.arange(-11,15);w=np.exp(-.5*((taps-d)/2.36)**2);w/=w.sum()
    z=np.zeros((16,82),np.float32)
    for i in range(16):
        v=taps+4*i
        if mode==0:v=np.abs(v)
        elif mode==1:v=np.where(v<0,-v-1,v)
        else:v=v.clip(0)
        np.add.at(z[i],v,w)
    return z
mats=torch.from_numpy(np.stack([matrix(d,m) for m in range(3) for d in offsets])).cuda()
z=torch.arange(22,device='cuda')-10.5;k=torch.exp(-.5*(z/2.36)**2);k/=k.sum()
def prep(hrs,count):
    patches=[]
    for h in hrs:
        for j in range(count):
            v=h if j%2 else h.transpose(1,0,2)
            if j%4<2:v=v[::-1]
            if j%6==0: y=0
            else:y=rng.randint(v.shape[0]-83)
            x=rng.randint(v.shape[1]-148)
            patches.append(np.ascontiguousarray(v[y:y+82,x:x+146]))
    banks=[]
    for j in range(0,len(patches),48):
        p=torch.from_numpy(np.stack(patches[j:j+48])).cuda().permute(0,3,1,2).float()
        p=F.conv2d(p,k.view(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3)
        a=(mats[:,None,None]@p[None]).round().clamp(0,255)
        y=.299*a[:,:,0]+.587*a[:,:,1]+.114*a[:,:,2]
        banks.append(y.half())
    return torch.cat(banks,1)
class Est(nn.Module):
    def __init__(self):
        super().__init__()
        self.f=nn.Sequential(nn.Conv2d(3,48,3,padding=1),nn.BatchNorm2d(48),nn.SiLU(),nn.Conv2d(48,48,3,padding=1),nn.BatchNorm2d(48),nn.SiLU(),nn.Conv2d(48,48,3,padding=1),nn.BatchNorm2d(48),nn.SiLU())
        self.h=nn.Sequential(nn.Linear(48*6*2,96),nn.SiLU(),nn.Linear(96,7))
    def forward(self,z):
        p=z.float()
        dy=p[:,:,1:]-p[:,:,:-1];dx=p[:,:,:,1:]-p[:,:,:,:-1];sd=((dy**2).mean((1,2,3))+(dx**2).mean((1,2,3))+.3).sqrt()[:,None,None,None]
        u=torch.cat([dy[:,:,:,:-1]/sd,dx[:,:,:-1]/sd,sd.log().expand(-1,1,15,31)/3],1)
        x=self.f(u.contiguous(memory_format=torch.channels_last))[:,:,:6,2:-2]
        return self.h(torch.cat([x.mean(3).flatten(1),x.square().mean(3).flatten(1)],1))
def patches(im):
    a=R.to_t(im)*255
    y=.299*a[0]+.587*a[1]+.114*a[2]
    return [v[:16,8:-8].unfold(1,32,4).permute(1,0,2).contiguous() for v in [y.T,y.T.flip([0]),y,y.flip([0])]]
def preds(p):
    keep=p.float().diff(dim=1).square().mean((1,2))>1
    p=p[keep]
    if len(p)==0:return np.nan
    prob=torch.cat([net(t[:,None]).softmax(1) for t in p.split(192)])
    return float((prob*torch.arange(7,device='cuda')*.5).sum(1).mean())
h=R.fit_hr(38);data=prep(h[:30],160);val=prep(h[30:],100)
net=Est().cuda().to(memory_format=torch.channels_last)
opt=torch.optim.AdamW(net.parameters(),lr=.0008,fused=True)
for i in range(1400):
   j=torch.randint(len(mats),(96,),device='cuda')
   ix=torch.randint(data.shape[1],(96,),device='cuda')
   p=data[j,ix]
   if i%2:p=p.flip([2])
   with torch.enable_grad():loss=F.cross_entropy(net(p[:,None]),j%7)
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
   if i==900:opt.param_groups[0]['lr']=.00025
net.eval()
for mode in range(3):
 print('held calibration ordered 0 to 3, mode',mode,[round(preds(val[mode*7+j]),3) for j in range(7)],flush=True)
z=np.array([[preds(p) for p in patches(a)] for a in R.targets()])
print('source left/right/top/bottom',z,'means',np.nanmean(z,0),'mean start - end',np.nanmean(z[:,::2]-z[:,1::2]),flush=True)
for mode in [0,1]:
 for off in [0,1,1.5]:
    import cv2
    v=[]
    for im in h[30:]:
        a=cv2.GaussianBlur(im,(0,0),2.36,borderType=[cv2.BORDER_REFLECT_101,cv2.BORDER_REFLECT][mode])
        a=cv2.resize(a,None,fx=.25,fy=.25,interpolation=cv2.INTER_CUBIC) if off==1.5 else a[int(off)::4,int(off)::4]
        v.append([preds(p) for p in patches(a)])
    v=np.array(v)
    print('true boundary calibration',mode,off,np.nanmean(v,0),'start minus end',np.nanmean(v[:,::2]-v[:,1::2]),flush=True)

