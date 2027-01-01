import torch,resolve as R,numpy as np
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True)
def edges(images):
    out=[]
    for im in images:
        x=R.to_t(im)
        for x in [x,x.transpose(1,2)]:
            p=x.unfold(-1,12,2).permute(1,2,3,0).reshape(-1,12,3)
            a=p[:,:3].mean(1); b=p[:,-3:].mean(1)
            ok=((p[:,:3]-a[:,None]).abs().amax((1,2))<.03)&((p[:,-3:]-b[:,None]).abs().amax((1,2))<.03)
            p=p[ok&((a-b).abs()>.14).sum(1).ge(2)&((a-b).abs().amax(1)>.3)]
            out.append(p)
    return torch.cat(out)
def extract(ims):
    # Both directions and all channel permutations reduce arbitrary channel bias.
    p=edges(ims)
    a=p[:,:3].mean(1);b=p[:,-3:].mean(1)
    out=[]
    for i in range(3):
        for j in range(3):
            if i==j:continue
            ai,bi,aj,bj=[v[:,k,None] for v,k in [(a,i),(b,i),(a,j),(b,j)]]
            ok=((ai-bi).abs()>.18)&((aj-bj).abs()>.13)
            ei=p[:,3:-3,i];ej=p[:,3:-3,j]
            s=(ei-ai)/(bi-ai+1e-7);t=(ej-aj)/(bj-aj+1e-7)
            ok=ok&(s>.08)&(s<.92)&(t>-.05)&(t<1.05)
            z=torch.stack([v.expand_as(ei)[ok] for v in (ai,bi,aj,bj,ei,ej)],1)
            out.extend([z,z[:,[1,0,3,2,4,5]]])
    return torch.cat(out)
class Prior(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body=torch.nn.Sequential(torch.nn.Linear(5,64),torch.nn.SiLU(),torch.nn.Linear(64,64),torch.nn.SiLU(),torch.nn.Linear(64,1))
    def forward(self,z):
        a,b,c,d,e=z.unbind(1)
        t=(e-a)/(b-a)
        corr=self.body(torch.stack([a,b,c,d,t],1)*2-1).flatten()
        return c+(d-c)*(t+.3*corr*t*(1-t))
def fitprior(data):
    net=Prior().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    for i in range(1400):
        q=data[torch.randint(len(data),(2048,),device='cuda')]
        with torch.enable_grad():
            err=(net(q[:,:5])-q[:,5])/(q[:,3]-q[:,2]).abs()
            loss=(err.square()+.025**2).sqrt().mean()
        opt.zero_grad();loss.backward();opt.step()
    net.requires_grad_(False);return net
def solve(net,data):
    q=data[torch.randperm(len(data),device='cuda')[:160000]].clamp(.00003,.99997)
    # Fit the inverse power and log-odds offset with the natural curvature prior.
    # Score forward predictions in I/O units to prevent contraction of the range.
    params=torch.tensor([.65,0.],device='cuda',requires_grad=True)
    opt=torch.optim.Adam([params],lr=.012)
    for i in range(600):
        p=q[torch.randint(len(q),(3072,),device='cuda')]
        with torch.enable_grad():
            z=torch.sigmoid(torch.logit(p[:,:5])*params[0]+params[1])
            pred=net(z).clamp(.00001,.99999)
            pred=torch.sigmoid((torch.logit(pred)-params[1])/params[0])
            e=(pred-p[:,5])/(p[:,3]-p[:,2]).abs()
            loss=(e.square()+.025**2).sqrt().add(.04).log().mean()
        opt.zero_grad();loss.backward();opt.step()
        params.data[0].clamp_(.32,1.25);params.data[1].clamp_(-.75,.75)
        if i==400:opt.param_groups[0]['lr']=.003
    return params.detach().cpu().numpy()
def linear(h):
    # Use the exact spatial model at its native continuous precision.
    u=torch.arange(-9,11,device='cuda')-.5;k=torch.exp(-.5*(u/2.3).square());k=k/k.sum()
    x=F.pad(R.to_t(h)[None],(8,8,8,8),'replicate')
    return F.conv2d(F.conv2d(x,k.view(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3),k.view(1,1,-1,1).expand(3,1,-1,1),stride=(4,1),groups=3)[0]
torch.manual_seed(13)
base=[linear(h) for h in R.fit_hr()[:36]]
prior=fitprior(extract([R.to_img(x) for x in base[:24]]))
for g,c in [(1.8,-.05),(1.8,.25),(1.8,-.35),(1.55,0),(2.1,0)]:
    ims=[R.to_img(torch.sigmoid(g*torch.logit(x.clamp(1e-7,1-1e-7))+c)) for x in base[24:]]
    print('cal',g,c,'expected',1/g,-c/g,'fit',solve(prior,extract(ims)),flush=True)
T=R.targets()
print('target',solve(prior,extract(T)),flush=True)
for group in [T[0::2],T[1::2],T[:5],T[5:]]:
    print('half',solve(prior,extract(group)),flush=True)


