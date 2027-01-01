import numpy as np
import torch
import resolve as R
import adapt

def equations(net,teacher,data):
    torch.backends.cuda.matmul.allow_tf32=False
    rng=np.random.RandomState(9331)
    pool=adapt.augment_training(data,516,True)
    conv=net.model[10]
    C=conv.in_channels
    G,B=R._new(C,3)
    tap=[]
    hook=conv.register_forward_pre_hook(lambda m,args: tap.append(args[0]))
    for idx,(h,a,b) in enumerate(pool):
        systems=[R._new(C,3),R._new(C,3)]
        energy=torch.zeros(2,device='cuda')
        for _ in range(4):
            rows=rng.randint(0,a.shape[1]-56+1,4)
            cols=rng.randint(0,a.shape[2]-56+1,4)
            batch=lambda img,k: torch.stack([img[:,k*r:k*(r+56),k*c:k*(c+56)] for r,c in zip(rows,cols)]).float()/255
            xa,xb,hr=batch(a,1),batch(b,1),batch(h,4)
            # Full precision for small corrections to a deployed FP32 readout.
            orig=teacher(xb).clamp(0,1)
            sr=net(torch.cat([xa,xb]))
            feat=tap.pop()
            iy=torch.as_tensor(rng.randint(24,200,512),device='cuda')
            ix=torch.as_tensor(rng.randint(24,200,512),device='cuda')
            patches=feat.unfold(2,3,1).unfold(3,3,1)[:,:,iy-1,ix-1]
            Z=patches.permute(0,2,1,3,4).reshape(8,512,9*C)
            Z=torch.cat([Z,torch.ones_like(Z[:,:,:1])],dim=2)
            for j,(pred,z) in enumerate(zip(sr.chunk(2),Z.chunk(2))):
                target=hr if j==0 else .55*hr+.45*orig
                residual=(target-pred.clamp(0,1))[:,:,iy,ix].permute(0,2,1)
                luma=residual[:,:,0]*.299+residual[:,:,1]*.587+residual[:,:,2]*.114
                energy[j]+=luma.square().mean()
                zr=z.reshape(-1,9*C+1)
                systems[j][0].add_((zr.T@zr).double())
                systems[j][1].add_((zr.T@residual.reshape(-1,3)).double())
        for j,(g,beta) in enumerate(systems):
            weight=(1 if j==0 else .22)*(energy[j]/4+.000144)**(-.72)
            G+=g*weight
            B+=beta*weight
    # Keep the response on clean uniform colors accurate at every x4 phase.
    # A color can be inferred from one HR pixel without extra training data.
    flat_g,flat_b=R._new(C,3)
    for idx,(h,_,_) in enumerate(data[:adapt.TRAIN]):
        ix=rng.randint(h.shape[2],size=8)
        iy=rng.randint(h.shape[1],size=8)
        colors=h[:,iy,ix].T.float()/255
        colors[:4]=colors[:4].mean(1,keepdim=True).expand(-1,3)
        patch=colors[:,:,None,None].expand(-1,-1,40,40).contiguous()
        sr=net(patch)
        f=tap.pop()
        z=f.unfold(2,3,1).unfold(3,3,1)[:,:,71:75,71:75]
        z=z.permute(0,2,3,1,4,5).reshape(-1,9*C)
        z=torch.cat([z,torch.ones_like(z[:,:1])],dim=1)
        err=(patch[:,:,:4,:4]-sr[:,:,72:76,72:76].clamp(0,1)).permute(0,2,3,1).reshape(-1,3)
        flat_g+=(z.T@z).double()
        flat_b+=(z.T@err).double()
    hook.remove()
    flat_weight=.13*G[-1,-1]/flat_g[-1,-1]
    G+=flat_weight*flat_g
    B+=flat_weight*flat_b
    return G,B

def trial():
    adapt.setup()
    data=adapt.examples()
    net=R.load().to(memory_format=torch.channels_last)
    teacher=R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(adapt.OUT,weights_only=True,map_location='cpu'))
    base=adapt.check(net,data)
    G,B=equations(net,teacher,data)
    last=net.model[10]
    original={k:v.clone() for k,v in last.state_dict().items()}
    solutions={}
    for ridge in [3e-4,1e-5]:
        sol=R._solve(G,B,ridge)
        solutions[ridge]=sol.cpu()
        for strength in [.4,1.]:
            last.load_state_dict(original)
            R._add(last,sol,gain=1/strength)
            v=adapt.check(net,data)-base
            print('ridge/strength',ridge,strength,'mean and median delta',v.mean(0),np.median(v,axis=0),'single scene worst',v.min(0),flush=True)
    torch.save(solutions, 'work/readout_candidates.pt')
if __name__=='__main__':
    trial()
