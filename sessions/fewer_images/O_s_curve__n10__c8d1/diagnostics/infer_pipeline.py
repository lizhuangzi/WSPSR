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
def patches(pyr, ids, k, frac):
    low=[];high=[]
    for i in range(len(ids)):
        p=pyr[ids[i]]
        y=rng.randint(p.shape[-2]-P+1);x=rng.randint(p.shape[-1]-P+1)
        pair=p[k[i]:k[i]+2,:,y:y+P,x:x+P]
        if rng.rand()<.5: pair=pair.transpose(-1,-2)
        low.append(pair[0]);high.append(pair[1])
    a=torch.stack(low).float();b=torch.stack(high).float()
    return torch.lerp(a,b,frac.view(-1,1,1,1))
def synth(pyr,ids=None,params=None):
    # Randomize both shoulders, exposure shift, optical width, and the curve family.
    if params is None:
        a=rng.uniform(.8,2.65,B);b=np.clip(a+rng.normal(0,.4,B),.65,3.)
        c=rng.uniform(-.7,.7,B)
        # parameterize by midpoint log-odds to decorrelate the two powers
        c=c+(a-b)*np.log(2)
        s=rng.uniform(1.35,3.62,B)
        mode=rng.choice([0,1,2],B,p=[.70,.17,.13])
    else:
        a,b,c,s,mode=(np.full(B,t) for t in params)
    idx=(np.asarray(s)-SIGMAS[0])/.4
    k=idx.astype(int).clip(0,5)
    frac=torch.tensor(idx-k,device=device,dtype=torch.float32).repeat_interleave(N)
    ids=rng.randint(len(pyr),size=B*N) if ids is None else ids
    z=patches(pyr,ids,np.repeat(k,N),frac)
    def rep(v): return torch.tensor(v,device=device,dtype=torch.float32)[:,None,None,None]
    a,b,c=rep(a),rep(b),rep(c)
    mode=rep(mode)
    def curve(x,a,b,c,mode):
        x=x.clamp(1e-7,1-1e-7)
        logit=a*x.log()-b*torch.log1p(-x)+c
        t=torch.sigmoid(logit)
        # normalized logistic response; approximate matched midtone slopes
        slope=4*a
        m=.5-.19*c
        lo=torch.sigmoid(-slope*m);hi=torch.sigmoid(slope*(1-m))
        alt=(torch.sigmoid(slope*(x-m))-lo)/(hi-lo)
        # continuous piecewise power curve, with shifted midtone
        v=torch.where(x<.5,.5*(2*x)**a,1-.5*(2-2*x).clamp_min(1e-7)**b)
        v=torch.sigmoid(torch.logit(v.clamp(1e-7,1-1e-7))+c)
        return torch.where(mode==0,t,torch.where(mode==1,alt,v))
    # Subrange exposure variation leaves RGB transitions affine before the response.
    scale=torch.rand(B*N,1,1,1,device=device)*.45+.55
    offset=torch.rand(B*N,1,1,1,device=device)*(1-scale)
    use=torch.rand(B*N,1,1,1,device=device)<.5
    z=torch.where(use,z*scale+offset,z)
    pars=[v.repeat_interleave(N,dim=0) for v in (a,b,c,mode)]
    x=(curve(z,*pars)*255).round()/255
    u=torch.linspace(0,1,513,device=device).view(1,1,1,-1)
    table=curve(u,a,b,c,mode).reshape(B,-1).contiguous()
    knots=torch.tensor([.025,.08,.18,.35,.5,.65,.82,.92,.975],device=device)
    j=torch.searchsorted(table,knots.expand(B,-1).contiguous()).clamp(1,512)
    v0=table.gather(1,j-1);v1=table.gather(1,j)
    q=(j-1+(knots-v0)/(v1-v0).clamp_min(1e-7))/512
    return x,torch.cat([q,rep(s).view(-1,1)/10],dim=1)
class Est(nn.Module):
    def __init__(self):
        super().__init__()
        seq=[]
        for i,(cin,cout,stride) in enumerate([(12,48,1),(48,48,1),(48,64,2),(64,64,1),(64,96,2),(96,96,1),(96,128,2)]):
            seq += [nn.Conv2d(cin,cout,3,stride,1),nn.GroupNorm(8,cout),nn.SiLU()]
        self.body=nn.Sequential(*seq)
        self.out=nn.Sequential(nn.Linear(256,192),nn.SiLU(),nn.Linear(192,10))
    def forward(self,x,n):
        sm=F.avg_pool2d(F.pad(x,(1,1,1,1),'reflect'),3,1)
        sm2=F.avg_pool2d(F.pad(x,(3,3,3,3),'reflect'),7,1)
        dx=(x[:,:,:,1:]-x[:,:,:,:-1]).abs()
        x=torch.cat([x,(x-sm)*12,(sm-sm2)*5,F.pad(dx,(0,1))*5],1).contiguous(memory_format=torch.channels_last)
        h=self.body(x).float()
        v=torch.cat([h.mean((2,3)),h.square().mean((2,3)).sqrt()],1)
        return self.out(v.reshape(-1,n,256).mean(1)).float()
def real_eval(est,images):
    out=[]
    for h in images:
        x=R.to_t(h)
        patches=x.unfold(1,P,16).unfold(2,P,16).permute(1,2,0,3,4).reshape(-1,3,P,P)
        patches=patches[patches.std((1,2,3))>.025]
        ids=torch.randperm(len(patches),device=device)[:192]
        ys=est(patches[ids],len(ids))
        out.append(ys[0].cpu().numpy())
    print('real samples:',np.array(out),'mean',np.mean(out,axis=0),flush=True)
def test(est,pyr):
    for params in [(1,1,0,2.45,0),(1.7,1.7,-.18,2.5,0),(2.1,2.1,0.,2.1,0),(1.7,1.25,-.2,2.5,1)]:
        xx=[];yy=[]
        for _ in range(3):
            x,y=synth(pyr,params=params)
            xx.append(est(x,N)); yy.append(y)
        print('validation',params,torch.cat(yy).mean(0).cpu().numpy(),torch.cat(xx).mean(0).cpu().numpy(),flush=True)
def run():
    pyr=[pyramid(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()[:36]]
    # Four generic scenes for estimator calibration, also inside the allowed training split.
    train=pyr[:-4];val=pyr[-4:]
    est=Est().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(est.parameters(),lr=.0006)
    t0=time.monotonic()
    for step in range(2400):
        x,y=synth(train)
        for g in opt.param_groups: g['lr']=.00005+.00055*(.5+.5*np.cos(np.pi*step/2400))
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            out=est(x,N)
            loss=F.smooth_l1_loss(out,y,beta=.03)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if (step+1)%600==0:
            print('step',step+1,'loss',loss.item(),'s',time.monotonic()-t0,flush=True)
    test(est,val);real_eval(est,R.targets())
if __name__=='__main__': run()

