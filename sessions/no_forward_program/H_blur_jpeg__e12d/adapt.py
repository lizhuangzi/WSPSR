"""Adapt the original RRDB from actual source observations and ordinary bicubic pairs.

Run with python -I run_gpu.py adapt.py. The clean-patch priors and four-view teacher
are used only to construct training labels. Only the edited RRDB state is saved.
"""
import math
import os
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R

DEV = "cuda"
OUT = "submission/edited.pt"
W = torch.tensor([.299, .587, .114], device=DEV).view(-1, 1, 1)
TRAIN_END = 30
VAL_END = 40

def luminance(x):
    return (x * W).sum(-3)

def basis(n):
    u = torch.arange(n, device=DEV)
    d = torch.cos(math.pi * (u + .5)[None] * u[:, None] / n) * math.sqrt(2/n)
    d[0] /= math.sqrt(2)
    return d

def blocks(y, n=8):
    return y.unfold(0,n,n).unfold(1,n,n)

def unblock(z):
    return z.permute(0,2,1,3).reshape(z.shape[0]*z.shape[2],-1)

def native_patches(y, side, stride):
    return y.unfold(0,side,stride).unfold(1,side,stride).reshape(-1,side*side)

def make_prior(images, side=6, count=72):
    # Fit the density of unmodified, overlapping clean LR patches. Discard patch DC.
    d = basis(side)
    ac = torch.kron(d.contiguous(),d.contiguous())[1:]
    samples=[]
    for im in images:
        y=luminance(im)*255
        p=native_patches(y,side,2)
        p=p[torch.randperm(len(p),device=DEV)[:7200]]
        for t in range(4):
            z=p[t::4].reshape(-1,side,side).rot90(t,[1,2])
            samples.append(z.reshape(-1,side*side)@ac.T)
    data=torch.cat(samples)
    dim=data.shape[1]
    # Partition by contrast and direction so rare sharp patches get components.
    strength=data.square().mean(1).clamp_min(.001).log()
    ids=torch.bucketize(strength,torch.quantile(strength,torch.arange(1,9,device=DEV)/9))
    angle=torch.atan2(data[:,side-1],data[:,0]).remainder(math.pi)
    ids=ids*8+(angle*8/math.pi).long().clamp(0,7)
    floor=torch.eye(dim,device=DEV)*.10
    cov=torch.stack([data[ids==k].T@data[ids==k]/max(1,int((ids==k).sum()))+floor for k in range(count)])
    mass=torch.bincount(ids,minlength=count)/len(ids)
    for it in range(38):
        sub=data[torch.randint(len(data),(40000,),device=DEV)]
        chol=torch.linalg.cholesky(cov)
        inv=torch.cholesky_inverse(chol)
        bias=mass.clamp_min(1.e-10).log()-chol.diagonal(dim1=1,dim2=2).log().sum(1)
        total=torch.zeros_like(cov)
        nc=torch.zeros_like(mass)
        for x in sub.split(5000):
            outer=(x[:,:,None]*x[:,None,:]).reshape(len(x),-1)
            logp=bias-.5*(outer@inv.reshape(count,-1).T)
            resp=logp.softmax(1)
            total+=(resp.T@outer).reshape_as(cov)
            nc+=resp.sum(0)
        empirical=total/nc[:,None,None].clamp_min(.01)
        blend=(nc/(nc+20)).view(-1,1,1)
        cov=blend*(.5*(empirical+empirical.transpose(1,2))+floor)+(1-blend)*cov
        mass=nc/nc.sum()
    return ac,cov,mass

def posterior_patches(y,prior,sigma):
    ac,cov,mass=prior
    size=round(math.sqrt(ac.shape[1]))
    eye=torch.eye(ac.shape[0],device=DEV)
    chol=torch.linalg.cholesky(cov+eye*sigma**2)
    inv=torch.cholesky_inverse(chol)
    bias=mass.clamp_min(1.e-10).log()-chol.diagonal(dim1=1,dim2=2).log().sum(1)
    padded=F.pad(y[None,None],(size-1,)*4,mode='reflect')
    h,w=y.shape
    rows=[]
    entries=F.unfold(padded,size)[0].T
    for p in entries.split(5000):
        v=p@ac.T
        outer=(v[:,:,None]*v[:,None,:]).flatten(1)
        logp=bias-.5*(outer@inv.flatten(1).T)
        # Retain the two highest-posterior mixture components per patch.
        top,idx=logp.topk(2,dim=1)
        weight=top.softmax(1)
        delta=torch.zeros_like(v)
        for j in range(2):
            corr=torch.bmm(inv[idx[:,j]],v[:,:,None])[:,:,0]
            delta+=weight[:,j,None]*corr
        rows.append(p-(sigma**2*delta)@ac)
    est=F.fold(torch.cat(rows).T[None].contiguous(),padded.shape[-2:],size)[0,0]
    return est[size-1:size-1+h,size-1:size-1+w]/size**2

def patch(a,y,x,p):
    return a[...,y:y+p,x:x+p]

def pos(a,p,rng):
    return tuple(int(rng.integers(0,s-p+1)) for s in a.shape[-2:])

def grid_stats(x):
    # Band-limit to the native image for grid measures. Caller supplies an
    # eight-aligned LR crop; omit four pixels on each side.
    y=luminance(x)*255
    def axis(a):
        g=(a[:,1:]-a[:,:-1]).abs()[4:-4,4:-4]
        phase=(torch.arange(g.shape[1],device=DEV)+4)%8
        return torch.stack([g[:,phase==7].mean(),g[:,phase!=7].mean()])
    return ((axis(y)+axis(y.T))/2).tolist()

def early_readout(net,teacher,target,clean,lr,hr):
    rng=np.random.default_rng(930)
    G,B=R._new(64,3)
    cache=[]
    hook=net.model[10].register_forward_pre_hook(lambda _m,inp:cache.append(inp[0]))
    for domain in [0,1]:
        imgs=target if domain==0 else lr
        for i,img in enumerate(imgs):
            y,x=pos(img,48,rng)
            X=patch(img,y,x,48)[None]
            if domain==0:
                goal=teacher(patch(clean[i],y,x,48)[None])[0]
            else:
                goal=patch(hr[i],4*y,4*x,192)
            out=net(X)[0]
            feat=cache.pop()
            err=goal-out
            err[:,:16]=0
            err[:,-16:]=0
            err[:,:,:16]=0
            err[:,:,-16:]=0
            R._gram(G,B,feat,err)
    hook.remove()
    R._add(net.model[10],.8*R._solve(G,B,.00015))
    R.save(net,OUT)

def down(x):
    return F.interpolate(x,size=(x.size(-2)//4,x.size(-1)//4),mode='bicubic',antialias=True,align_corners=False)

def eval_targets(net,images,clean):
    results=[]
    for i,img in enumerate(images):
        p=128
        y,x=((s-p)//16*8 for s in img.shape[-2:])
        a=patch(img,y,x,p)
        b=patch(clean[i],y,x,p)
        pred=down(net(a[None]))[0].clamp(0,1)
        g=grid_stats(pred)
        def rms(v):return float(v.square().mean().sqrt())*255
        lo=lambda v:F.avg_pool2d(luminance(v)[None,None],16,16)
        v=luminance(a)
        e=(v[8:-8,9:-7]-v[8:-8,8:-8])
        de=(luminance(pred)[8:-8,9:-7]-luminance(pred)[8:-8,8:-8])
        top=e.abs()>=torch.quantile(e.abs(),.95).clamp_min(.008)
        retain=float((de[top]*e[top]).sum()/e[top].square().sum().clamp_min(1e-12))
        results.append([*g,rms((luminance(b)-luminance(pred))[5:-5,5:-5]),rms(lo(a)-lo(pred)),retain])
    v=np.array(results)
    return np.r_[np.mean(v[:,0]/v[:,1]),v.mean(0)[2:]]

def eval_generic(net,lr,hr):
    scores=[]
    for a,b in zip(lr,hr):
        p=144
        y,x=((s-p)//2 for s in a.shape[-2:])
        o=net(patch(a,y,x,p)[None])[0]
        scores.append(R.psnr_y(o,patch(b,4*y,4*x,4*p),border=32))
    return np.array(scores)


def tile_sr(net,x,ensemble=False):
    h,w=x.shape[-2:]
    out=torch.empty(3,4*h,4*w,device=DEV)
    for y in range(0,h,176):
        for k in range(0,w,176):
            y0=max(0,y-20)
            x0=max(0,k-20)
            y1=min(y+176,h)
            x1=min(k+176,w)
            area=x[:,y0:y1+20,x0:x1+20][None]
            pred=net(area)
            if ensemble:
                pred+=net(area.flip([2])).flip([2])
                tr=area.transpose(2,3).contiguous()
                pred+=net(tr).transpose(2,3)
                pred+=net(tr.flip([2])).flip([2]).transpose(2,3)
                pred/=4
            out[:,4*y:4*y1,4*k:4*x1]=pred[0,:,4*(y-y0):4*(y1-y0),4*(k-x0):4*(x1-x0)]
    return out

def aug(x,index):
    if index & 1:
        x = x.flip([-1])
    if index & 2:
        x = x.flip([-2])
    return x.transpose(-2,-1) if index&4 else x

def train_stage(net,target,ref,lr,hr,steps,lr_peak,callback,seed):
    rng=np.random.default_rng(seed)
    for p in net.parameters():
        p.requires_grad_(True)
    opt=torch.optim.Adam(net.parameters(),lr=lr_peak)
    p=48
    for s in range(1,steps+1):
        xs=[]
        ys=[]
        for inputs,labels,count in [(target,ref,6),(lr,hr,4)]:
            for _ in range(count):
                i=rng.integers(len(inputs))
                y,x=pos(inputs[i],p,rng)
                a=rng.integers(8)
                xs.append(aug(patch(inputs[i],y,x,p),a))
                tr=patch(labels[i],4*y,4*x,4*p)
                if tr.dtype == torch.uint8:
                    tr = tr.float() / 255.
                ys.append(aug(tr,a))
        X=torch.stack(xs)
        Y=torch.stack(ys)[...,16:-16,16:-16]
        opt.param_groups[0]['lr']=lr_peak*(.15+.85*.5*(1+math.cos(math.pi*(s-1)/steps)))
        with torch.enable_grad():
            pred=net(X)[...,16:-16,16:-16]
            err=pred-Y
            lum=luminance(err)
            target_loss=(err[:6].square()+.002**2).sqrt().mean()+2.5*lum[:6].square().mean()
            generic_loss=(err[6:].square()+.003**2).sqrt().mean()+1.5*lum[6:].square().mean()
            loss=target_loss+.6*generic_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.5)
        opt.step()
        if s in [steps//4,steps//2,steps]:
            callback(s)
    opt.zero_grad(set_to_none=True)
    for p in net.parameters():
        p.requires_grad_(False)


class ConditionalPrior(torch.nn.Module):
    """Conditionals of ordinary clean 8x8 patch coefficients, learned without pairs."""
    def __init__(self,units):
        super().__init__()
        self.register_buffer('units',units)
        gen=torch.Generator().manual_seed(3401)
        groups=torch.randperm(64,generator=gen).reshape(8,8)
        self.register_buffer('groups',groups)
        self.register_buffer('context_ids',torch.stack([torch.tensor([i for i in range(64) if i not in g]) for g in groups]))
        self.register_buffer('inverse',groups.flatten().argsort())
        self.ring=torch.nn.Sequential(torch.nn.Linear(512,320),torch.nn.SiLU(),
                                      torch.nn.Linear(320,192),torch.nn.SiLU())
        self.heads=torch.nn.ModuleList([
            torch.nn.Sequential(torch.nn.Linear(248,160),torch.nn.SiLU(),
                                torch.nn.Linear(160,128),torch.nn.SiLU(),torch.nn.Linear(128,16))
            for _ in range(8)])
    def forward(self,ring,center):
        dc=ring[:,:,0].mean(1)
        around=ring.clone()
        around[:,:,0]-=dc[:,None]
        rel=center.clone()
        rel[:,0]-=dc
        f=self.ring(torch.asinh(around/self.units).flatten(1))
        current=torch.asinh(rel/self.units)
        pred=torch.stack([head(torch.cat([f,current[:,ids]],1))
                          for head,ids in zip(self.heads,self.context_ids)],1)
        mean,ls=pred.chunk(2,-1)
        mean=mean.flatten(1)[:,self.inverse]*self.units
        mean[:,0]+=dc
        width=(F.softplus(ls.flatten(1)[:,self.inverse])+.025)*self.units
        return mean,width

def natural_contexts(images):
    d=basis(8)
    grids=[]
    for phase in range(32):
        for im in images:
            # Rotate real samples and vary patch origin. All coefficients remain intact.
            y=aug(luminance(im),phase%8)*255
            i,j=torch.randint(8,(2,)).tolist()
            z=d@blocks(y[i:,j:])@d.T
            grids.append(z.flatten(2).half())
    return grids

def patch_context(z):
    # Natural 3x3 array of patches, center supplied separately to the conditional heads.
    h,w,_=z.shape
    p=F.pad(z.permute(2,0,1)[None],(1,1,1,1),mode='replicate')[0].permute(1,2,0)
    ring=torch.stack([p[i:i+h,j:j+w] for i in range(3) for j in range(3) if (i,j)!=(1,1)],2)
    return ring.view(-1,8,64),z.reshape(-1,64)

def fit_conditional(images,steps=11500):
    torch.manual_seed(1807)
    grids=natural_contexts(images)
    pool=torch.cat([z[1:-1:4,1:-1:4].reshape(-1,64).float() for z in grids[::5]])
    units=pool.abs().mean(0).clamp_min(1.5)
    units[0]=65
    model=ConditionalPrior(units).to(DEV)
    opt=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.0001)
    rng=np.random.default_rng(228)
    dy=torch.tensor([-1,-1,-1,0,0,1,1,1],device=DEV)
    dx=torch.tensor([-1,0,1,-1,1,-1,0,1],device=DEV)
    for it in range(steps):
        ring=[]
        centers=[]
        for idx in rng.integers(len(grids),size=8):
            z=grids[idx]
            y=torch.randint(1,z.size(0)-1,(128,),device=DEV)
            x=torch.randint(1,z.size(1)-1,(128,),device=DEV)
            ring.append(z[y[:,None]+dy,x[:,None]+dx])
            centers.append(z[y,x])
        v=torch.cat(centers).float()
        with torch.enable_grad():
            mu,s=model(torch.cat(ring).float(),v)
            # Student t (three degrees of freedom), variable-wise clean log density.
            loss=(torch.log(s)+2*torch.log1p(((v-mu)/s).square()/3)).mean()
            loss+=.04*F.smooth_l1_loss(mu/model.units,v/model.units)
        opt.param_groups[0]['lr']=.0012*(.08+.92*.5*(1+math.cos(math.pi*it/steps)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        if (it + 1) % 1000 == 0:
            print('clean conditional update', it+1, round(float(loss),3), flush=True)
    model.eval()
    return model

def observations(x):
    y=luminance(x)*255
    h,w=y.shape
    y=F.pad(y[None,None],(0,(-w)%8,0,(-h)%8),mode='replicate')[0,0]
    d=basis(8)
    obs=d@blocks(y)@d.T
    inside=(blocks(y).amin((-1,-2))>2)&(blocks(y).amax((-1,-2))<253)
    vals=obs[inside].abs()
    radii=torch.empty((8,8),device=DEV)
    for i in range(8):
        for j in range(8):
            v=vals[:,i,j]
            useful=v[v>3.5]
            radii[i,j]=torch.quantile(useful,.25).clamp(6,130)*.5 if len(useful)>=12 else min(52,4+(i+j)**1.55)
    radii[0,0]=8
    return y,obs,radii

def bounded_mean(mu,s,observed,radius):
    # Expected clean coefficient within a local interval of the native observation.
    # Use double precision for small tail masses in the CDF difference.
    rt=math.sqrt(3)
    a=((observed-radius-mu)/s).double()/rt
    b=((observed+radius-mu)/s).double()/rt
    mass=(b.atan()-a.atan()+b/(1+b*b)-a/(1+a*a))/math.pi
    m=(rt/math.pi)*(1/(1+a*a)-1/(1+b*b))/mass.clamp_min(1.e-15)
    return (mu+s*m.float()).clamp(observed-radius,observed+radius)

def initial_coefficients(obs,r,prior,check=False):
    d=basis(8)
    init=obs.clone()
    withheld=torch.zeros_like(obs,dtype=torch.bool)
    if check:
        # Withhold native medium/low frequency evidence in a sparse set of blocks.
        # The placeholders are optimizer initial values; held entries have no fidelity loss.
        gen=torch.Generator(device=DEV).manual_seed(5428)
        h,w=obs.shape[:2]
        i=torch.arange(h,device=DEV)[:,None].expand(h,w)
        j=torch.arange(w,device=DEV)[None,:].expand(h,w)
        eligible=(i%2==0)&(j%2==0)
        k=torch.randint(1,12,(h,w),generator=gen,device=DEV)
        withheld[i[eligible],j[eligible],k[eligible]//4,k[eligible]%4]=True
        init[withheld]=0
    yhat=unblock(d.T@init@d).clamp(0,255)
    for sigma in [6.,4.3,3.15,2.35,1.8,1.35]:
        natural=posterior_patches(yhat,prior,sigma)
        z=d@blocks(natural)@d.T
        var=r.square()*(.35+.30*(obs.abs()<2))
        delta=(z-obs)*var/(var+sigma**2)
        fitted=obs+delta.clamp(-r,r)
        yhat=unblock(d.T@torch.where(withheld,z,fitted)@d).clamp(0,255)
    base=d@blocks(yhat)@d.T
    return base,withheld,init

def reconstruct_rgb(x,raw,z):
    d=basis(8)
    h,w=x.shape[-2:]
    y=unblock(d.T@z@d)
    return (x+(y[:h,:w]-raw[:h,:w])/255).clamp(0,1)

def initial_restore(x,prior):
    raw,obs,r=observations(x)
    base,_,_=initial_coefficients(obs,r,prior)
    return reconstruct_rgb(x,raw,base)

def conditional_restore(x,prior,conditional,check=False):
    raw,obs,r=observations(x)
    base,withheld,init=initial_coefficients(obs,r,prior,check)
    z=base.clone()
    for _ in range(7):
        ring,center=patch_context(z.flatten(2))
        means=[]
        widths=[]
        for a,b in zip(ring.split(2048),center.split(2048)):
            mu,s=conditional(a,b)
            means.append(mu)
            widths.append(s)
        mu=torch.cat(means).reshape_as(z)
        s=torch.cat(widths).reshape_as(z)*1.18
        proposal=torch.where(withheld,mu,bounded_mean(mu,s,obs,r))
        z=.25*z+.75*(.14*base+.86*proposal)
    aligned=z
    z=join_priors(obs,r,aligned,withheld,conditional)
    if check:
        return torch.stack([((v[withheld]-obs[withheld]).square().mean()).sqrt() for v in (init,base,aligned,z)])
    return tuple(reconstruct_rgb(x,raw,v) for v in (base,aligned,z))

def across_phases(y,conditional,sigma,shifts):
    # Each offset joins different neighbors in a clean patch. Averaging these
    # estimates keeps an arbitrary patch boundary from becoming an output edge.
    d=basis(8)
    h,w=y.shape
    src=F.pad(y[None,None],(8,8,8,8),mode='reflect')[0,0]
    result=torch.zeros_like(y)
    for i,j in shifts:
        tile=src[i:i+h+8,j:j+w+8]
        z=d@blocks(tile)@d.T
        ring,ctr=patch_context(z.flatten(2))
        mu,s=conditional(ring,ctr)
        delta=mu.reshape_as(z)-z
        s=s.reshape_as(z)
        variance=(3*s.square()+delta.square())/4
        natural=unblock(d.T@(z+delta*sigma**2/(variance+sigma**2))@d)
        result+=natural[8-i:8-i+h,8-j:8-j+w]
    return result/len(shifts)

def join_priors(obs,r,aligned,withheld,conditional):
    d=basis(8)
    z=aligned.clone()
    shifts=[(0,3),(2,7),(4,4),(6,1),(1,6),(3,1),(5,5),(7,2)]
    for it,sigma in enumerate([5.,4.6,4.1,3.7,3.3,2.9,2.6,2.3,2.0,1.7]):
        y=unblock(d.T@z@d).clamp(0,255)
        natural=across_phases(y,conditional,sigma,shifts[it%2::2])
        proposed=d@blocks(natural)@d.T
        # The aligned conditional retains cross-block directional evidence.
        # The translated conditionals reward a continuous edge on either side.
        var=r.square()*(.38+.25*(obs.abs()<2))
        delta=(proposed-obs)*var/(var+sigma**2)
        z=torch.where(withheld,proposed,obs+delta.clamp(-r,r))
        z=.90*z+.10*aligned
    return z

def chroma_guidance(x,clean):
    y=luminance(clean)[None,None]
    c=(x-luminance(x))[None]
    k=x.new_tensor([1,4,6,4,1])/16
    def low(a):
        n=a.size(1)
        kernel=(k[:,None]*k[None,:]).expand(n,1,5,5)
        return F.conv2d(F.pad(a,(2,2,2,2),mode='reflect'),kernel,groups=n)
    def avg(a):
        return F.avg_pool2d(F.pad(a,(4,4,4,4),mode='reflect'),9,1)
    yc,cc=low(y),low(c)
    ym,cm=avg(yc),avg(cc)
    cov=avg(yc*cc)-ym*cm
    vy=(avg(yc.square())-ym.square()).clamp_min(0)+(2/255)**2
    vc=(avg(cc.square())-cm.square()).clamp_min(0)+(1/255)**2
    beta=(cov/vy).clamp(-2,2)
    confidence=(cov.square()/(vy*vc)).clamp(0,1)
    detail=.85*confidence*(beta*(y-yc)-(c-cc))
    detail=detail[0].clamp(-.06,.06)
    return (clean+detail-luminance(detail)).clamp(0,1)

def color_stats(x):
    # Ratio of fine chroma to fine luma, measured with the same linear filters.
    y=luminance(x)
    c=x-y
    def hp(a):return a-F.avg_pool2d(F.pad(a[None],(1,1,1,1),mode='reflect'),3,1)[0]
    return float((hp(c).square().mean()/hp(y[None]).square().mean().clamp_min(1.e-12)).sqrt())

def full_target_metrics(sr,source,reference):
    output=down(sr[None])[0].clamp(0,1)
    g0,g1=grid_stats(output)
    orig=luminance(source)
    pred=luminance(output)
    rms=lambda v:float(v.square().mean().sqrt())*255
    diff=pred-orig
    metrics=[g0/g1,rms((pred-luminance(reference))[4:-4,4:-4]),
             rms(F.avg_pool2d(diff[None,None],16,16))]
    for span in [1,5]:
        true=orig[:,span:]-orig[:,:-span]
        est=pred[:,span:]-pred[:,:-span]
        select=true.abs()>=true.abs().quantile(.95).clamp_min(.008)
        metrics.append(float((true[select]*est[select]).sum()/true[select].square().sum().clamp_min(1.e-12)))
    metrics.append(color_stats(output))
    return metrics

def direct_sr(net,img):
    # The full-image audit includes the native image borders and uses ordinary inference.
    return net(img[None])[0]

def audit(net,teacher,target,clean,lrs,hrs):
    base=[]
    edited=[]
    for a,r in zip(target,clean):
        base.append(full_target_metrics(direct_sr(teacher,a),a,r))
        edited.append(full_target_metrics(direct_sr(net,a),a,r))
    base,edited=np.array(base),np.array(edited)
    print('full source original mean',base.mean(0).round(4),flush=True)
    print('full source adapted mean',edited.mean(0).round(4),flush=True)
    print('full source grid ratios before/after',np.stack([base[:,0],edited[:,0]]).round(3),flush=True)
    print('full source grid reductions',int((edited[:,0]<base[:,0]).sum()),'/ 20',flush=True)
    scores=[]
    for a,b in zip(lrs[TRAIN_END:],hrs[TRAIN_END:]):
        scores.append([R.psnr_y(direct_sr(model,a),b) for model in (teacher,net)])
    v=np.array(scores)
    print('full bicubic original',v[:,0].round(3))
    print('full bicubic adapted',v[:,1].round(3))
    print('full bicubic paired delta',(v[:,1]-v[:,0]).round(3))
    print('full bicubic means (selection images, reserved images)',v[:10].mean(0).round(4),v[10:].mean(0).round(4),flush=True)

def refine(net,teacher,target,clean,lrs,hrs,base):
    train_ids=[i for i in range(20) if i%5!=4]
    val_ids=[i for i in range(20) if i%5==4]
    subset=lambda xs,ids:[xs[i] for i in ids]
    refs=[(tile_sr(teacher,clean[i],True).clamp(0,1)*255).round().byte() for i in train_ids]
    best=eval_targets(net,subset(target,val_ids),subset(clean,val_ids))[1]
    def check(step):
        nonlocal best
        metrics=eval_targets(net,subset(target,val_ids),subset(clean,val_ids))
        delta=eval_generic(net,lrs[TRAIN_END:VAL_END],hrs[TRAIN_END:VAL_END])-base
        print('step',step,'withheld native metrics',metrics.round(3),'bicubic deltas',delta.round(3),flush=True)
        if delta.mean()>-.5 and delta.min()>-1.15 and metrics[1]<best:
            best=metrics[1]
            R.save(net,OUT)
    train_stage(net,subset(target,train_ids),refs,lrs[:TRAIN_END],hrs[:TRAIN_END],1800,3.5e-5,check,3903)
    net.load_state_dict(torch.load(OUT,map_location=DEV,weights_only=True),strict=True)
    for k,v in net.state_dict().items():
        assert torch.isfinite(v).all(),k
    print('selected all target crops',eval_targets(net,target,clean).round(3),flush=True)

def main():
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    os.makedirs('submission',exist_ok=True)
    raws=R.fit_hr()
    hrs=[R.to_t(h) for h in raws]
    lrs=[R.to_t(R.bicubic(h)) for h in raws]
    del raws
    target=[R.to_t(t) for t in R.targets()]
    net,teacher=R.load(),R.load()
    validation_lr=lrs[TRAIN_END:VAL_END]
    validation_hr=hrs[TRAIN_END:VAL_END]
    baseline=eval_generic(net,validation_lr,validation_hr)
    print('ordinary original crop scores',baseline.round(3),flush=True)
    prior=make_prior(lrs[:TRAIN_END])
    initial=[initial_restore(t,prior) for t in target]
    train_ids=[i for i in range(20) if i%5!=4]
    early_readout(net,teacher,[target[i] for i in train_ids],[initial[i] for i in train_ids],
                  lrs[:TRAIN_END],hrs[:TRAIN_END])
    print('ordinary readout crop deltas',(eval_generic(net,validation_lr,validation_hr)-baseline).round(3),flush=True)
    print('readout target crop metrics',eval_targets(net,target,initial).round(3),flush=True)
    cond=fit_conditional(lrs[:TRAIN_END])
    hidden_errors=[]
    references=[]
    for i,t in enumerate(target):
        if i%5==4:
            hidden_errors.append(conditional_restore(t,prior,cond,check=True).cpu().numpy())
        mixture_estimate,aligned,cross=conditional_restore(t,prior,cond)
        blend=.2*mixture_estimate+.2*aligned+.6*cross
        references.append(chroma_guidance(t,blend))
    print('masked native coefficient RMSE',np.array(hidden_errors).round(2),flush=True)
    print('source/ref mean native chroma detail',np.mean([color_stats(x) for x in target]),
          np.mean([color_stats(x) for x in references]),flush=True)
    print('original target crop metrics',eval_targets(teacher,target,references).round(3),flush=True)
    refine(net,teacher,target,references,lrs,hrs,baseline)
    audit(net,teacher,target,references,lrs,hrs)

if __name__=='__main__':
    main()

