import sys, numpy as np, torch, resolve as R
import torch.nn.functional as F
sys.path.insert(0,'work')
from degrade import degrade
np.set_printoptions(precision=4,suppress=True)
def train_readout(net, teacher):
    # Weighted least squares for the final 3x3 convolution. Use a stride
    # of 3 for sampled HR pixels, visiting all sixteen upsampling phases.
    rng=np.random.RandomState(1157)
    G,B=R._new(64,3)
    zref=[]
    def hook(module,args): zref.append(args[0])
    hookid=net.model[10].register_forward_pre_hook(hook)
    lum=torch.tensor([.299,.587,.114],device='cuda').view(1,3,1,1)
    for i,h in enumerate(R.fit_hr(38)):
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        hr=R.to_t(h)
        for domain,l in enumerate([degrade(h),R.bicubic(h)]):
            lr=R.to_t(l);gh=torch.zeros_like(G);bh=torch.zeros_like(B)
            e=0.
            for batch in range(2):
                coords=[(rng.randint(l.shape[0]-72+1),rng.randint(l.shape[1]-72+1)) for _ in range(6)]
                x=torch.stack([lr[:,y:y+72,k:k+72] for y,k in coords]).contiguous(memory_format=torch.channels_last)
                y=torch.stack([hr[:,4*j:4*(j+72),4*k:4*(k+72)] for j,k in coords])
                pred=net(x)
                z=zref.pop()
                d=y-pred;e+=float(((d[:,:,16:-16,16:-16]*lum).sum(1)**2).mean())
                if domain: d=.55*d+.45*(teacher(x)-pred)
                zy,zx=rng.randint(0,3,2)+16
                X=F.unfold(z[:,:,zy-1:-15,zx-1:-15],3,stride=3).transpose(1,2).reshape(-1,576)
                t=d[:,:,zy:-16:3,zx:-16:3].permute(0,2,3,1).reshape(-1,3)
                X=torch.cat([X,torch.ones_like(X[:,:1])],1)
                gh+=(X.T@X).double();bh+=(X.T@t).double()
            weight=1/(.5*e+.000045)
            if domain: weight*=.78
            G+=weight*gh;B+=weight*bh
    hookid.remove()
    return R._solve(G,B,1.5e-5)
def trial():
    net=R.load().to(memory_format=torch.channels_last)
    teacher=R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    # Accurate normal equations (the final solve is in double precision).
    torch.backends.cuda.matmul.allow_tf32=False
    sol=train_readout(net,teacher)
    olds=[];news=[]
    for h in R.fit_hr()[38:]:
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]);hr=R.to_t(h)
        old=[];new=[]
        for a in [degrade(h),R.bicubic(h)]:
            x=R.to_t(a)[None].contiguous(memory_format=torch.channels_last)
            org=net(x)[0];R._add(net.model[10],sol)
            upd=net(x)[0];R._add(net.model[10],-sol)
            old.append(R.psnr_y(org,hr))
            new.append([R.psnr_y(org+g*(upd-org),hr) for g in [.25,.5,1.]])
        olds.append(old);news.append(new)
    d=np.array(news)-np.array(olds)[:,:,None]
    print('before readout full model/clean',np.array(olds),'means',np.mean(olds,0),flush=True)
    print('readout gains mean model and clean for .25, .50, 1.0',d.mean(0),'per image at 0.5',d[:,:,1],flush=True)
if __name__=='__main__':trial()


