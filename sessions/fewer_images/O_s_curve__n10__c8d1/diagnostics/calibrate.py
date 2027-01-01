"""Simulation calibration. Fit curve and blur indicators from bags of image patches."""
import torch, numpy as np, time
import torch.nn.functional as F
import resolve as R
from torch import nn
np.set_printoptions(precision=3,suppress=True,linewidth=200)
torch.manual_seed(120)
rng=np.random.RandomState(120)
device='cuda'
SIGMAS=[1.3,1.7,2.1,2.5,2.9,3.3,3.7]
COUNT=36
P=40
B=14
N=6
def pyramid(h):
    im=R.to_t(h)[None]
    out=[]
    u=torch.arange(-11,13,device=device)-.5
    for s in SIGMAS:
        k=torch.exp(-.5*(u/s).square());k=k/k.sum()
        x=F.pad(im,(10,10,10,10),'replicate')
        x=F.conv2d(x,k.view(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3)
        x=F.conv2d(x,k.view(1,1,-1,1).expand(3,1,-1,1),stride=(4,1),groups=3)
        out.append(x[0].half().contiguous())
    return torch.stack(out)
# The second estimator uses monochrome crops with controlled output endpoints.
# This removes exposure and scene chromaticity as shortcuts.
def setup(pyrs):
    banks=[]
    for pyr in pyrs:
        # Store patches at aligned locations in all optical-width variants.
        p=pyr.unfold(2,P,24).unfold(3,P,24).reshape(len(SIGMAS),-1,P,P).transpose(0,1)
        ss=p[:,3].float().std((1,2))
        ids=torch.nonzero(ss>.023).flatten()
        ids=ids[torch.randperm(len(ids),device='cuda')[:440]]
        banks.append(p[ids].contiguous())
    return torch.cat(banks)
def table(B, force=None):
    u=torch.linspace(0,1,513,device='cuda')[None,:].expand(B,-1).clamp(1e-7,1-1e-7)
    def draw(lo,hi):return torch.rand(B,1,device='cuda')*(hi-lo)+lo
    exponent=draw(1.1,2.65); shift=draw(-.65,.65); skew=draw(-.4,.4)
    typ=torch.randint(0,3,(B,1),device='cuda')
    if force:
        exponent[:]=force[0];shift[:]=force[1];skew[:]=force[2];typ[:]=force[3]
    g=exponent+skew;h=exponent-skew
    logits=g*(2*u).log()-h*(2*(1-u)).log()+shift
    logistic=torch.sigmoid(logits)
    m=.5-shift/(4*exponent)
    slope=4*exponent
    l=torch.sigmoid(-slope*m);r=torch.sigmoid(slope*(1-m))
    normalized=(torch.sigmoid(slope*(u-m))-l)/(r-l)
    piece=torch.where(u<.5,.5*(2*u)**g,1-.5*(2-2*u)**h)
    piece=torch.sigmoid(torch.logit(piece.clamp(1e-7,1-1e-7))+shift)
    lut=torch.where(typ==0,logistic,torch.where(typ==1,normalized,piece)).contiguous()
    lut[:,0]=0;lut[:,-1]=1
    return lut
knots=torch.tensor([.025,.08,.18,.35,.5,.65,.82,.92,.975],device='cuda')
def inverse(lut,vals):
    j=torch.searchsorted(lut,vals.contiguous()).clamp(1,512)
    v=lut.gather(1,j-1)
    return (j-1+(vals-v)/(lut.gather(1,j)-v).clamp_min(1e-8))/512
def synth2(bank,count,n,force=None,controlled=True):
    lut=table(count,force)
    if force: idx=(force[4]-1.3)/.4+torch.zeros(count,device='cuda')
    else: idx=1.1+torch.rand(count,device='cuda')*2.5
    idx=idx.repeat_interleave(n);k=idx.long()
    ids=torch.randint(len(bank),(count*n,),device='cuda')
    p=torch.lerp(bank[ids,k].float(),bank[ids,k+1].float(),(idx-k)[:,None,None])
    p=p.reshape(count,n,-1)
    if controlled:
        lo=p.amin(-1);hi=p.amax(-1)
        # Choose endpoints from the observed output ranges, independently of the
        # degradation label. Retain some natural crops for cross-calibration.
        sel=torch.randint(len(ranges),(count,n),device='cuda')
        vmin=inverse(lut,ranges[sel,0]);vmax=inverse(lut,ranges[sel,1])
        z=vmin[:,:,None]+(p-lo[:,:,None])*(vmax-vmin)[:,:,None]/(hi-lo).clamp_min(.004)[:,:,None]
        p=torch.where(torch.rand(count,n,1,device='cuda')<.85,z,p)
    pos=(p.reshape(count,-1).clamp(0,1)*512).clamp_max(511.9999);i=pos.long()
    y=torch.lerp(lut.gather(1,i),lut.gather(1,i+1),pos-i)
    y=(y.reshape(-1,1,P,P)*255).round()/255
    return y,inverse(lut,knots.expand(count,-1))
class Cal(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for i,j,s in [(7,48,1),(48,48,1),(48,64,2),(64,64,1),(64,96,2),(96,96,1),(96,112,2)]:
            layers.extend([nn.Conv2d(i,j,3,s,1),nn.GroupNorm(8,j),nn.SiLU()])
        self.net=nn.Sequential(*layers)
        self.read=nn.Sequential(nn.Linear(224,160),nn.SiLU(),nn.Linear(160,9))
    def forward(self,x,n):
        g=F.avg_pool2d(F.pad(x,(1,1,1,1),'reflect'),3,1)
        g2=F.avg_pool2d(F.pad(x,(3,3,3,3),'reflect'),7,1)
        h=(x-g)
        neigh=F.avg_pool2d(F.pad(h.abs(),(3,3,3,3),'reflect'),7,1).clamp_min(.002)
        feat=torch.cat([x,h/neigh,(g-g2)/neigh,(x-x.mean((2,3),keepdim=True))/x.std((2,3),keepdim=True).clamp_min(.01),neigh*10,h*12,(g-g2)*5],1)
        v=self.net(feat.contiguous(memory_format=torch.channels_last)).float()
        v=torch.cat([v.mean((2,3)),v.square().mean((2,3)).sqrt()],1)
        return self.read(v.reshape(-1,n,224).mean(1)).float()
def outputs(est,imgs):
    patches=[]
    for im in imgs:
        p=R.to_t(im).unfold(1,P,18).unfold(2,P,18).reshape(-1,1,P,P)
        p=p[p.std((1,2,3))>.035]
        ids=torch.randperm(len(p),device='cuda')[:320]
        p=p[ids];patches.append(p)
    for p in patches:
        print('image',est(p,len(p))[0].cpu().numpy())
    p=torch.cat(patches)
    vals=[est(p[torch.randperm(len(p),device='cuda')[:192]],192)[0].cpu().numpy() for _ in range(15)]
    print('MIXED',np.mean(vals,0),np.std(vals,0),flush=True)
if __name__=='__main__':
    hr=R.fit_hr()[:36]
    tr=setup([pyramid(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in hr[:30]])
    va=setup([pyramid(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in hr[30:]])
    rp=[]
    for im in R.targets():
        p=R.to_t(im).unfold(1,P,16).unfold(2,P,16).reshape(-1,P*P)
        p=p[p.std(1)>.035]
        rp.append(torch.stack([p.amin(1),p.amax(1)],1))
    ranges=torch.cat(rp)
    est=Cal().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(est.parameters(),lr=.0005)
    for i in range(4500):
        x,y=synth2(tr,12,10)
        opt.param_groups[0]['lr']=.00004+.00046*(.5+.5*np.cos(np.pi*i/4500))
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            pred=est(x,10);loss=F.smooth_l1_loss(pred,y,beta=.02)
        opt.zero_grad();loss.backward();opt.step()
        if (i+1)%1500==0:print(i+1,loss.item(),flush=True)
    for prm in [(1.8,-.05,0,0,2.3),(1.8,.35,0,0,2.3),(1.8,-.35,0,0,2.3),(2.1,0,0,1,2.3),(1.6,0,0,2,2.3),(1.4,0,0,0,2.3),(2.1,-.1,.2,0,2.6)]:
        x,y=synth2(va,12,12,prm,False)
        print('NATURAL',prm,'true',y[0].cpu().numpy(),'est',est(x,12).mean(0).cpu().numpy())
    outputs(est,R.targets())


