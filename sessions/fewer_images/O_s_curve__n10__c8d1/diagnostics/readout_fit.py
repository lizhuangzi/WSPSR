"""Fit candidate final convolutions on training scenes only."""
import torch, numpy as np,torch.nn.functional as F
import resolve as R
from adapt import make_pairs,real_pairs,batch,confidence
def equations(net):
    torch.manual_seed(135)
    rng=np.random.RandomState(135)
    groups=[R._new(64,3) for _ in range(3)]
    orig,var=make_pairs(7341);targets,small=real_pairs()
    teacher=R.load().to(memory_format=torch.channels_last)
    weights=torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    capture=[]
    hook=net.model[10].register_forward_pre_hook(lambda m,args:capture.append(args[0]))
    for it in range(105):
        X,Y,p=batch(orig,var,targets,small,rng,6800)
        ev=confidence(X[6:],True)
        low=F.avg_pool2d(Y[6:],4,4)
        desired=Y[6:]+F.interpolate((1-ev[:5])*(X[6:11]-low),scale_factor=4,mode='bilinear',align_corners=False)
        p=torch.lerp(X[11:],p,ev[5:])
        with torch.autocast('cuda',dtype=torch.float16):
            pred=net(X).float()
            proxy=teacher(torch.cat([X[:6],p]).contiguous(memory_format=torch.channels_last)).float()
        # Preserve ordinary detail and fit real photographs only at low frequencies.
        real_err=F.avg_pool2d(proxy[6:]-pred[11:],8,8)
        residual=torch.cat([.83*proxy[:6]+.17*Y[:6]-pred[:6],desired-pred[6:11],
                            F.interpolate(real_err,size=pred.shape[-2:],mode='bilinear',align_corners=False)])
        crop=lambda z:z[:,:,20:-20,20:-20]
        clean_rms=(crop((weights*(proxy[:6]-Y[:6])).sum(1,keepdim=True)).square().mean((1,2,3))+1e-7).sqrt()
        src_rms=(crop((weights*residual[6:]).sum(1,keepdim=True)).square().mean((1,2,3))+1e-7).sqrt()
        w=torch.cat([(.035/clean_rms.clamp(.005,.11)).square(),(.04/src_rms.clamp(.013,.11)).square()])
        y=torch.randint(20,pred.shape[-2]-20,(640,),device='cuda')
        x=torch.randint(20,pred.shape[-1]-20,(640,),device='cuda')
        z=capture.pop().float()
        M=torch.stack([z[:,:,y+u,x+v] for u in (-1,0,1) for v in (-1,0,1)],dim=2).flatten(1,2).transpose(1,2)
        M=torch.cat([M,torch.ones_like(M[:,:,:1])],2)
        rhs=residual[:,:,y,x].transpose(1,2)
        for group,sl in zip(groups,(slice(0,6),slice(6,11),slice(11,12))):
            mat=M[sl].reshape(-1,577).contiguous()
            targ=rhs[sl].reshape(-1,3).contiguous()
            weighted=(M[sl]*w[sl,None,None]).reshape(-1,577)
            group[0].add_((weighted.T@mat).double())
            group[1].add_((weighted.T@targ).double())
    hook.remove()
    return groups

def update(net,eq,ordinary,lam,gain):
    G=eq[0][0]*ordinary+eq[1][0]+.55*eq[2][0]
    B=eq[0][1]*ordinary+eq[1][1]+.55*eq[2][1]
    sol=R._solve(G,B,lam)
    R._add(net.model[10],sol*gain)
def evaluate(net):
    vals=[]
    for hr in R.fit_hr()[36:]:
        hr=hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8]
        pair=[]
        for im in (R.bicubic(hr),degrade(hr)):
            v=[]
            for fy,fx in [(.17,.15),(.62,.71)]:
                y=int((im.shape[0]-112)*fy);x=int((im.shape[1]-112)*fx)
                p=R.to_t(im[y:y+112,x:x+112])[None]
                v.append(R.psnr_y(net(p)[0],R.to_t(hr[4*y:4*y+448,4*x:4*x+448]),24))
            pair.append(np.mean(v))
        vals.append(pair)
    return np.asarray(vals)
if __name__=='__main__':
    from degrade import degrade
    net=R.load()
    state=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(state)
    eq=equations(net)
    orig=evaluate(net)
    torch.save([[t.cpu() for t in g] for g in eq],'work/readout_eq.pt')
    print('start',orig.mean(0))
    for cw,lam,gain in [(1.,.001,1.),(2.,.001,.75),(.5,.001,.75),(1.,.008,1.)]:
        net.load_state_dict(state)
        update(net,eq,cw,lam,gain)
        d=evaluate(net)-orig
        print(cw,lam,gain,'changes',d.mean(0),'min/max',d.min(0),d.max(0),flush=True)

