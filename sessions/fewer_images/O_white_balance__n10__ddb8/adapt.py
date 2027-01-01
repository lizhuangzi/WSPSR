"""Adapt a 4x RRDB from the supplied weights, 34 training scenes and unpaired LR.

Upload degrade.py before running this script with the case relay. The remaining
16 generic scenes are used for evaluation. The exported object is a plain state
dictionary for the original architecture.
"""
import sys, math, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import resolve as R
from degrade import degrade

DEV = 'cuda'
GAINS = (233/255, 1., 1.10)
GAMMA = 1.30
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True

def inverse(x):
    return (x / x.new_tensor(GAINS).view(-1,1,1)).clamp(0,1).pow(1/GAMMA)

def gpu8(a):
    return torch.from_numpy(np.ascontiguousarray(a)).cuda().permute(2,0,1)

def dataset():
    H=[]; B=[]; D=[]
    for h in R.fit_hr():
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        H.append(gpu8(h));B.append(gpu8(R.bicubic(h)));D.append(gpu8(degrade(h)))
    return H,B,D,[gpu8(a) for a in R.targets()]

class LocalEvidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs=nn.ModuleList([nn.Conv2d(a,b,3,padding=1) for a,b in [(3,16),(16,16),(16,16),(16,16),(16,2)]])
    def forward(self,x):
        for m in self.convs[:-1]:
            x=F.leaky_relu(m(x),.2)
        return self.convs[-1](x).clamp(-3,3)

def rand_patch(a,p,rng):
    y=rng.randint(a.shape[1]-p+1);x=rng.randint(a.shape[2]-p+1)
    return a[:,y:y+p,x:x+p]

def learn_risk(H,B,D,T):
    rng=np.random.RandomState(7621);torch.manual_seed(7621)
    m=LocalEvidence().cuda();teacher=R.load()
    # True bicubic reconstruction difficulty, in squared 8-bit luminance codes
    # at LR sites. It gives the local network a separate target for texture.
    difficulty=[]
    for i in range(34):
        a=B[i][None].float()/255
        sr=teacher(a)[0].clamp(0,1)
        e=((sr-H[i].float()/255)*sr.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
        difficulty.append(F.avg_pool2d((255*e)[None,None].square(),4,4)[0].half())
    del teacher
    # Start with calibrated color-opponent and spatial high-pass features.
    w=m.convs[0].weight
    for j,vec in enumerate([[1,-1,0],[0,-1,1],[1,-233/255,0],[0,-1.1,1],[.299,.587,.114],[1,0,0],[0,1,0],[0,0,1]]):
        v=w.new_tensor(vec)
        w[j].zero_();w[j,:,1,1]=v*3
        w[8+j]=-v[:,None,None]*2/9;w[8+j,:,1,1]+=v*2
    m.convs[0].bias.zero_()
    opt=torch.optim.AdamW(m.parameters(),lr=.0017)
    for step in range(7200):
        clean=[];source=[];risk=[]
        for j in range(20):
            k=rng.randint(34);a=B[k];P=64
            y=rng.randint(a.shape[1]-P+1);x=rng.randint(a.shape[2]-P+1)
            sl=(slice(None),slice(y,y+P),slice(x,x+P))
            b=a[sl].float()/255;d=D[k][sl].float()/255
            r=difficulty[k][sl].float()
            if j<10:
                if rng.rand()<.35:b=b[[2,1,0]]
                mid=b.mean(0,keepdim=True);sat=rng.uniform(.6,1.3)
                if rng.rand()<.08:sat=rng.uniform(0,.15)
                b=mid+sat*(b-mid)
                b=(b.clamp(0,1).pow(rng.uniform(.82,1.22))*rng.uniform(.84,1.13)).clamp(0,1)
                if rng.rand()<.3:
                    b=(b*b.new_tensor(rng.uniform(.91,1.09,3))[:,None,None]).clamp(0,1)
                d=(b.pow(GAMMA)*b.new_tensor(GAINS)[:,None,None]).clamp(0,1)
            if j>=17:
                d=rand_patch(T[rng.randint(8)],P,rng).float()/255;b=inverse(d)
            if rng.rand()<.5:b=b.flip(2);d=d.flip(2);r=r.flip(2)
            clean.append(b);source.append(d);risk.append(r)
        x=torch.stack(clean+source);r=torch.stack(risk)
        x=(x+(torch.rand_like(x)-.5)/255).clamp(0,1)
        q=(F.avg_pool2d(r[:,:,3:-3,3:-3],15,8)+.45).log()*.5-math.log(4)
        lab=torch.cat([torch.zeros(20),torch.ones(20)]).cuda()
        with torch.enable_grad():
            raw=x
            for lay in m.convs[:-1]:raw=F.leaky_relu(lay(raw),.2)
            raw=m.convs[-1](raw)[:,:,3:-3,3:-3]
            a=raw[:,0].clamp(-3,3).mean((1,2))*2.5
            z=F.avg_pool2d(raw[:,1:2],15,8)
            classify=F.binary_cross_entropy_with_logits(a,lab)
            ranking=F.softplus(.5-a[20:]+a[:20]).mean()
            reg=F.smooth_l1_loss(z[:17],q[:17])+F.smooth_l1_loss(z[20:37],q[:17])
            loss=classify+.40*ranking+.27*reg
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step in [4000,5900]:
            for g in opt.param_groups:g['lr']*=.38
    return m
# Number of full-width features left for the analytical branch.

def make_side(local, intercept=.24, slope=.36, cap=.13, risk_weight=.26, boost=1.06, strength=.94):
    """Write weights for a context-dependent RGB correction in reserved channels."""
    side={}
    def add(name,oc,ic):
        w=torch.zeros(oc,ic,3,3);b=torch.zeros(oc)
        side[name]=(w,b)
        return w,b
    first,b=add('model.0',8,3)
    for c in range(3):first[c,c,1,1]=1

    def make_rdb(i,j,widths):
        prefix=f'model.1.sub.{i}.RDB{j}.conv'
        layers=[];ic=8
        for k,oc in enumerate([*widths,8],1):
            layers.append(add(f'{prefix}{k}.0',oc,ic))
            ic+=oc
        return layers

    def simple(i,j):
        return make_rdb(i,j,[0]*4)[-1]

    def put(w,oc,ic,val,dy=0,dx=0):
        w[oc,ic,1+dy,1+dx]+=val

    def eye(w,coef):
        for c in range(8):put(w,c,c,coef)

    # First block extracts a domain score, an error estimate and two color flags.
    # Keep input RGB through the first RDB to account for its outer skip.
    layers=make_rdb(0,1,[16]*4)
    for j,layer in enumerate(local.convs):
        w,b=layers[j]
        p=layer.weight.detach().cpu();q=layer.bias.detach().cpu()
        if j==0:
            w[:,:3]=p;b[:]=q
        elif j<4:
            s=8+16*(j-1);w[:,s:s+16]=p;b[:]=q
        else:
            w[3:5,-16:]=5*p;b[3:5]=5*q
    layers=make_rdb(0,2,[6,0,0,0])
    w,b=layers[0]
    put(w,0,3,1);b[0]=3
    put(w,1,3,1);b[1]=-3
    for c,k,t in [(0,2,233.25),(2,4,254.25)]:
        put(w,k,c,2550);put(w,k+1,c,2550)
        b[k]=-10*t;b[k+1]=-10*t-5
        if c==2:
            for row in [k,k+1]:
                put(w,row,2,2550/16);put(w,row,1,-2550/16)

    w,b=layers[-1]
    put(w,3,3,-5)
    put(w,3,8,5/.8);put(w,3,9,-5/.8);b[3]=5*(-3-.2*6/.8)
    for c,k in [(5,10),(6,12)]:
        put(w,c,k,1.25);put(w,c,k+1,-1.25);b[c]=-1.25
    w,b=simple(0,3)
    eye(w,-5)
    for c in range(8):
        put(w,c,[3,3,4,4,5,5,6,6][c],25)
        if c<3:put(w,c,c,-25)

    def pool_block(i, stride, distance=None):
        # Four streams carry learned scores. The two pairs after them carry
        # bounded masks and their copies at the block entrance. A pixel above
        # the red limit excludes the source within 252 LR pixels. Blue
        # saturation is positive evidence within a smaller, 144-pixel radius.
        flags=[4,6] if i<=12 else [4]
        rot=1 if stride in (1,4,16,64) else -1
        dirs=[(-1,-rot),(1,rot),(-1,rot),(1,-rot)]
        if distance in (1,2,4):factors=[[1],[1],[-5]+[0]*(distance-1)+[5]]
        elif distance==8:factors=[[-1,0,0,0,1],[1],[5,0,0,0,5]]
        elif distance==12:factors=[[-1,0,0,0,1],[1,0,-1,0,1],[5,0,5,0,5]]
        else:factors=None
        for j in range(3):
            pol=[]
            for c in range(4):
                active=(c<2 and stride<=32) or (c>=2 and stride<=8)
                if factors and active:
                    pol.append([v*(.68 if j==2 else 1) for v in factors[j]])
                else:pol.append([0] if j==2 else [1])
            ax=[c for c,p in enumerate(pol) if len(p)>2]
            hi=[c for c,p in enumerate(pol) if len(p)>4]
            shifts=[len(ax),len(ax),len(hi),len(hi)]
            widths=[q+2*len(flags)+1 for q in shifts]
            layers=make_rdb(i,j+1,widths)
            starts=[8+sum(widths[:k]) for k in range(4)]
            for k,c in enumerate(ax):
                dy,dx=dirs[c]
                put(layers[0][0],k,c,1,dy,dx)
                put(layers[1][0],k,starts[0]+k,-1,dy,dx)
            for k,c in enumerate(hi):
                dy,dx=dirs[c]
                put(layers[2][0],k,starts[1]+ax.index(c),-5,dy,dx)
                put(layers[3][0],k,starts[2]+k,-1,dy,dx)
            for k in range(4):
                w,b=layers[k];b[-1]=1
                for q,c in enumerate(flags):
                    h=shifts[k]+2*q
                    if k==0:
                        w[h:h+2,c]=10
                    else:
                        prev=starts[k-1]+shifts[k-1]+2*q
                        w[h:h+2,prev]=2.5;w[h:h+2,prev+1]=-2.5
                        w[h:h+2,starts[k-1]+widths[k-1]-1]=-2.5
                    b[h]=-2.5;b[h+1]=-7.5
            w,b=layers[-1]
            for c,p in enumerate(pol):
                put(w,c,c,-5)
                for power,coef in enumerate(p):
                    if not coef:continue
                    dy,dx=dirs[c] if power%2 else (0,0)
                    if power<2:put(w,c,c,5*coef,dy,dx)
                    elif power<4:put(w,c,starts[1]+ax.index(c),-25*coef,dy,dx)
                    else:put(w,c,starts[3]+hi.index(c),-25*coef,dy,dx)
            if distance is None and j==2:
                for c in range(4):
                    w[c,:4]=0
                    put(w,c,c,-30)
                    for v in [2*(c//2),2*(c//2)+1]:put(w,c,v,12.5)
            for q,c in enumerate(flags):
                h=starts[3]+shifts[3]+2*q
                for out in ([c,c+1] if j==2 else [c]):
                    gain=6.25 if j==2 else 1.25
                    put(w,out,h,gain);put(w,out,h+1,-gain)
                    put(w,out,starts[3]+widths[3]-1,-gain)
                    put(w,out,out,-5)
                    if j==2:put(w,out,c+1,-25)
            if 6 not in flags and j==2:
                put(w,6,6,-5);put(w,7,7,-5)

    i=1
    for stride,chunks in [(1,[1]),(2,[2]),(4,[4]),(8,[8]),(16,[12,4]),(32,[12,12,8]),(64,[12]*5+[4])]:
        for d in chunks:
            pool_block(i,stride,d);i+=1
        if stride<64:pool_block(i,stride);i+=1
    assert i==22
    # min(u,v) bounds the tone change using the predicted bicubic error.
    # u is the source score; v is the texture-dependent upper bound.
    u=torch.zeros(8);u[:2]=slope/2
    v=torch.zeros(8);v[2:4]=risk_weight/2
    layers=make_rdb(22,1,[1,2,0,0])
    w,b=layers[0];w[0,:,1,1]=5*(u-v);b[0]=5*(intercept-cap)
    w,b=layers[1]
    z=1.25*u-.25*v;z[4]=-12;z[6]=boost
    w[:,:8,1,1]=5*z;w[:,8,1,1]=-1.25
    b[0]=5*(1.25*intercept-.25*cap);b[1]=b[0]-5
    w,b=layers[-1];put(w,0,9,1.25);put(w,0,10,-1.25);b[0]=-1.25
    simple(22,2);w,b=simple(22,3)
    eye(w,-5);put(w,0,0,25);put(w,0,1,-50)
    w,b=add('model.1.sub.23',8,8);put(w,3,0,1)
    # RGB passes along the original outer feature skip into the upsampler.
    # Piecewise-linear inverse curve and a centered three-strip approximation to its
    # product with the gate. Both endpoints of the product are exact.
    knots=[0.,.025,.12,.36,.68,233/255]
    blur=torch.tensor([[1,2,1],[2,4,2],[1,2,1]])/16
    bases=[];biases=[]
    w,b=add('model.3',3*len(knots)+1,8)
    for c in range(3):
        ts=np.array(knots+[1.]);ds=np.minimum(ts/GAINS[c],1)**(1/GAMMA)-ts
        slopes=np.diff(ds)/np.diff(ts);changes=np.diff(slopes)
        coeff=np.r_[slopes[0]-.2/.8*changes.sum(),changes/.8]
        offs=float(.2*np.sum(changes*np.array(knots[1:]))/.8)
        bases.append(coeff);biases.append(offs)
        for q,t in enumerate(knots):
            ix=c*len(knots)+q;w[ix,c]=blur;b[ix]=-t
    w[-1,3]=blur
    N=3;head=4*N+4
    w,b=add('model.6',head,3*len(knots)+1)
    dmin=np.zeros(3);drange=np.array([.34,.24,.24])
    for c in range(3):
        for j in range(N+1):
            ix=c*N+j if j<N else 4*N+c
            for k,coef in enumerate(bases[c]):w[ix,c*len(knots)+k]=blur*float(coef/drange[c])
            b[ix]=(biases[c]-dmin[c])/drange[c]
            if j<N:
                w[ix,-1]=N*blur;b[ix]-=j+1
                b[ix]+=.5
            elif c==2:b[ix]+=.5
    for j in range(N):w[3*N+j,-1]=N*blur;b[3*N+j]=-j-.5
    w[-1,-1]=blur
    w,b=add('model.8',6,head)
    for c in range(3):
        vec=torch.zeros(head)
        vec[c*N:c*N+N]=drange[c]/(.8*N)
        vec[3*N:4*N]=-drange[c]/(.8*N)
        vec[4*N+c]=-.2/.8*drange[c]
        vec[-1]=dmin[c]
        w[c,:,1,1]=vec;w[c+3,:,1,1]=-vec
        if c==2:b[c]=drange[c]*.125;b[c+3]=-b[c]
    w,b=add('model.10',3,6)
    for c in range(3):put(w,c,c,strength/1.2);put(w,c,c+3,-strength/1.2)
    return side
def collect_grams(net, B, D, T):
    rng=np.random.RandomState(191)
    grams={};handles=[]
    for name,mod in net.named_modules():
        if not isinstance(mod,nn.Conv2d):continue
        def capture(m,inp,out,key=name):
            z=inp[0].detach().permute(0,2,3,1).reshape(-1,inp[0].shape[1])
            z=z[::max(1,z.shape[0]//1024)]
            g=z.T@z
            if key in grams:grams[key].add_(g)
            else:grams[key]=g
        handles.append(mod.register_forward_hook(capture))
    for i in range(24):
        pool=(B[:34],D[:34],T[:6])[i%3]
        net(torch.stack([rand_patch(pool[rng.randint(len(pool))],36,rng) for j in range(8)]).float()/255)
    for h in handles:h.remove()
    return grams

def innovations(G):
    G=G.double()
    reg=G.diagonal().mean().clamp_min(1e-15)*1e-5
    return (torch.linalg.inv(G+torch.eye(len(G),device=DEV)*reg).diagonal().abs()+1e-15).reciprocal()

def choose(scores,n):
    return sorted(scores.argsort(descending=True)[:n].tolist())

def prune(base,side,B,D,T):
    gram=collect_grams(base,B,D,T)
    modules=dict(base.named_modules())
    original={n:m for n,m in modules.items() if isinstance(m,nn.Conv2d)}
    scores=[]
    for i in range(23):
        for j in range(1,4):
            pre=f'model.1.sub.{i}.RDB{j}.conv'
            g=innovations(gram[pre+'5.0'])[:64]
            energy=sum(original[pre+str(k)+'.0'].weight[:,:64].square().sum((0,2,3)) for k in range(1,6))
            v=g*energy;scores.append(v/v.mean().clamp_min(1e-15))
    outer=choose(torch.stack(scores).mean(0),56)
    # For each convolution store which original feature indices the compact
    # path retained, plus its positions in the final standard-size state dict.
    specs={}
    def layout(groups):
        kept=[];main=[];aux=[];offset=0
        for dim,idx in groups:
            kept.extend(offset+k for k in idx)
            main.extend(range(offset,offset+len(idx)))
            aux.extend(range(offset+len(idx),offset+dim))
            offset+=dim
        return kept,main,aux
    raw=(3,list(range(3)));outer_group=(64,outer)
    def record(name,inputs,output):
        ki,mi,ai=layout(inputs);ko,mo,ao=layout([output])
        if name=='model.0':ai=[0,1,2]
        if name=='model.10':ao=[0,1,2]
        specs[name]=(ki,ko,mi,mo,ai,ao)
    record('model.0',[raw],outer_group)
    for i in range(23):
        for j in range(1,4):
            pre=f'model.1.sub.{i}.RDB{j}.conv'
            g=innovations(gram[pre+'5.0'])
            groups=[outer_group]
            for k in range(1,6):
                name=pre+str(k)+'.0'
                if k==5:out=outer_group
                else:
                    nside=side[name][0].shape[0]
                    start=64+32*(k-1)
                    energy=sum(original[pre+str(q)+'.0'].weight[:,start:start+32].square().sum((0,2,3)) for q in range(k+1,6))
                    out=(32,choose(g[start:start+32]*energy,32-nside))
                record(name,groups,out);groups.append(out)
    record('model.1.sub.23',[outer_group],outer_group)
    prev=outer_group
    for k,nxt in [(3,6),(6,8),(8,10),(10,None)]:
        name=f'model.{k}'
        if nxt:
            nside=side[name][0].shape[0];later=f'model.{nxt}'
            out=(64,choose(innovations(gram[later])*original[later].weight.square().sum((0,2,3)),64-nside))
        else:out=raw
        record(name,[prev],out);prev=out
    net=copy.deepcopy(base)
    for name,(ki,ko,*_) in specs.items():
        m=original[name]; W=m.weight[ko]
        dropped=sorted(set(range(m.in_channels))-set(ki))
        reduced=W[:,ki].clone()
        if dropped:
            g=gram[name].double();G=g[ki][:,ki]
            lam=G.diagonal().mean().clamp_min(1e-18)*1e-5
            mix=torch.linalg.solve(G+lam*torch.eye(len(ki),device=DEV),g[ki][:,dropped])
            reduced+=torch.einsum('odhw,id->oihw',W[:,dropped],mix.float())
        replacement=nn.Conv2d(len(ki),len(ko),3,padding=1,device=DEV)
        replacement.weight.copy_(reduced);replacement.bias.copy_(m.bias[ko])
        parent,key=name.rsplit('.',1)
        setattr(net.get_submodule(parent),key,replacement)
    return net,specs

def fuse(net,specs,side):
    full=R.load()
    for name,(_,_,mi,mo,ai,ao) in specs.items():
        m=full.get_submodule(name);compact=net.get_submodule(name)
        m.weight.zero_();m.bias.zero_()
        rows=torch.tensor(mo,device=DEV)[:,None]
        m.weight[rows,mi]=compact.weight;m.bias[mo]=compact.bias
        w,b=side[name]
        if len(ao) and len(ai):
            assert list(w.shape[:2])==[len(ao),len(ai)],(name,w.shape,len(ao),len(ai))
            rows=torch.tensor(ao,device=DEV)[:,None]
            m.weight[rows,ai]=w.cuda();m.bias[ao]+=b.cuda()
    return full

def base_fit(net,teacher,H,B,D,T,checkpoint,steps=2380):
    rng=np.random.RandomState(871)
    for p in net.parameters():p.requires_grad_(True)
    opt=torch.optim.Adam(net.parameters(),lr=1e-4)
    for step in range(steps):
        xx=[];yy=[]
        for j in range(10):
            i=rng.randint(34);a=B[i] if j<8 else D[i]
            p=48;y=rng.randint(a.shape[1]-p+1);x=rng.randint(a.shape[2]-p+1)
            patch=a[:,y:y+p,x:x+p].float()/255
            truth=H[i][:,4*y:4*(y+p),4*x:4*(x+p)].float()/255
            if j<7 and rng.rand()<.28:
                perm=rng.permutation(3).tolist();patch=patch[perm];truth=truth[perm]
            if j==7:
                smooth=F.avg_pool2d(F.pad(patch[None],(4,4,4,4),mode='reflect'),9,1)[0]
                mix=rng.uniform(0,1)
                patch=mix*smooth+(1-mix)*patch.mean((1,2),keepdim=True)
            if j==9 and rng.rand()<.5:patch=rand_patch(T[rng.randint(8)],p,rng).float()/255
            if rng.rand()<.5:patch=patch.flip(-1);truth=truth.flip(-1)
            if rng.rand()<.5:patch=patch.transpose(1,2);truth=truth.transpose(1,2)
            xx.append(patch);yy.append(truth)
        X=torch.stack(xx);Y=torch.stack(yy[:7])
        ref=teacher(X)
        with torch.enable_grad():
            out=net(X)
            trim=lambda z:z[:,:,8:-8,8:-8]
            kd=trim(out-ref)
            diff=trim(out[:7]-Y)
            scale=trim(ref[:7]-Y).square().mean((1,2,3),keepdim=True).sqrt().clamp(.003,.14)
            w=(.04/scale).sqrt().clamp(.6,2.8)
            kd_weight=torch.cat([w,w.new_full((1,1,1,1),2.5),w.new_ones(2,1,1,1)])
            loss=.57*((kd.square()+.0005**2).sqrt()*kd_weight).mean()
            loss+=.16*(F.avg_pool2d(kd,8,8).abs()*kd_weight).mean()
            yt=(diff*diff.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
            loss+=.27*(yt.square()/scale).mean()
        for g in opt.param_groups:g['lr']=7e-6+1.05e-4*(1+math.cos(math.pi*step/steps))/2
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if step+1 in (120,800,1600,steps):
            checkpoint(net,step+1)
            print('distillation step',step+1,'loss',round(float(loss.detach()),6),flush=True)
    for p in net.parameters():p.requires_grad_(False)
def calibrate_flat_evidence(model,B,D):
    old=copy.deepcopy(model);rng=np.random.RandomState(721);torch.manual_seed(721)
    opt=torch.optim.Adam(model.parameters(),lr=.00022)
    def maps(m,x):
        for layer in m.convs[:-1]:x=F.leaky_relu(layer(x),.2)
        return m.convs[-1](x)
    for step in range(1000):
        x=torch.stack([rand_patch((B if j%2 else D)[rng.randint(34)],48,rng) for j in range(20)]).float()/255
        flat=x[:7].mean((2,3),keepdim=True)
        if step%2==0:flat=flat.mean(1,keepdim=True).expand_as(flat)
        flat=(flat*float(rng.uniform(.08,1.45))).clamp(0,1)
        near=(flat+rng.uniform(0,.007)*(x[:7]-flat)).clamp(0,1)
        X=torch.cat([x,near.mul(255).round()/255],0)
        target=maps(old,X).detach()
        with torch.enable_grad():
            out=maps(model,X)
            loss=F.smooth_l1_loss(out[:20],target[:20])+.25*F.smooth_l1_loss(out[20:,0],target[20:,0])
            loss+=.65*F.relu(out[20:,1]+2.8).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return model

def calibrate_sr(net,teacher,H,B,D,T,steps=1050):
    rng=np.random.RandomState(722)
    for p in net.parameters():p.requires_grad_(True)
    opt=torch.optim.Adam(net.parameters(),lr=3e-5)
    for step in range(steps):
        xx=[];yy=[]
        for j in range(10):
            i=rng.randint(34);a=B[i] if j!=6 else D[i];P=40
            y=rng.randint(a.shape[1]-P+1);x=rng.randint(a.shape[2]-P+1)
            z=a[:,y:y+P,x:x+P].float()/255
            hr=H[i][:,4*y:4*(y+P),4*x:4*(x+P)].float()/255
            if j<6:
                if rng.rand()<.4:z=z.flip(-1);hr=hr.flip(-1)
                yy.append(hr)
            if j>=7:
                # Sample a palette from the fitting images. Include neutral,
                # tinted, and almost uniform fields at several exposures.
                rgb=z[:,rng.randint(P),rng.randint(P)].view(3,1,1)
                if j==7 or rng.rand()<.33:rgb=rgb.mean().expand_as(rgb)
                rgb=(rgb*rng.uniform(.12,1.5)).clamp(0,1).mul(255).round()/255
                z=rgb.expand_as(z)
                if j==9 and step%2:
                    z=(z+.00065*torch.randn_like(z)).clamp(0,1).mul(255).round()/255
            xx.append(z)
        X=torch.stack(xx);Y=torch.stack(yy)
        ref=teacher(X)
        with torch.enable_grad():
            o=net(X)
            kd=(o[:7]-ref[:7])[:,:,4:-4,4:-4]
            e=(o[:6]-Y)[:,:,8:-8,8:-8]
            sc=(ref[:6]-Y)[:,:,8:-8,8:-8].square().mean((1,2,3),keepdim=True).sqrt().clamp(.003,.12)
            dc=(o[7:]-F.interpolate(X[7:],scale_factor=4,mode='nearest'))[:,:,4:-4,4:-4]
            if step%2:
                dc=torch.cat([dc[:2],(o[9:]-ref[9:])[:,:,4:-4,4:-4]],0)
            # Include the worst flat pixels, where padding or small DC
            # offsets can move an otherwise constant output across an 8-bit bin.
            flat=dc.abs().flatten(1)
            tail=flat.topk(max(1,flat.shape[1]//40),1).values
            loss=.53*(kd.square()+.00045**2).sqrt().mean()
            loss+=.24*(e.square()/sc).mean()
            loss+=.23*(F.relu(flat-.0005).mean()+F.relu(tail-.0008).mean())
        for g in opt.param_groups:g['lr']=2e-6+3e-5*(1+math.cos(math.pi*step/steps))/2
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
    for p in net.parameters():p.requires_grad_(False)
def fit_output_head(net, full, specs, B):
    """Calibrate the two final SR convolutions on uniform fields and natural patches."""
    rng=np.random.RandomState(3097);torch.manual_seed(3097)
    keep8=specs['model.8'][2];keep10=specs['model.10'][2]
    reps={}
    def upstream(layer,inputs,out):reps['h']=inputs[0][:,keep8].detach()
    def tail(layer,inputs,out):reps['m']=inputs[0][:,keep10].detach()
    handles=[full.model[8].register_forward_hook(upstream),full.model[10].register_forward_hook(tail)]
    train=[[],[],[],[]]
    def collect(X,uniform):
        pred=full(X)
        core=net.model[10](reps['m'])
        h=pred.shape[2];w=pred.shape[3];n=len(X)
        # All sample centers have enough support for both final convolutions.
        if uniform:
            goal=X[:,:,:1,:1].expand_as(core)
            severity=(X[:,:,:1,:1]-core)[:,:,4:-4,4:-4].abs().amax(1).reshape(n,-1)
            hard=severity.topk(36,1).indices
            rand=torch.as_tensor(rng.randint(0,(h-8)*(w-8),(n,42)),device=DEV)
            near=torch.tensor(rng.randint(0,9,(n,36)),device=DEV)*(w-8)+torch.tensor(rng.randint(0,w-8,(n,36)),device=DEV)
            site=torch.cat([hard,rand,near,(h-8)*(w-8)-1-near],1)
        else:
            goal=core
            site=torch.as_tensor(rng.randint(0,(h-8)*(w-8),(n,128)),device=DEV)
        bi=torch.arange(n,device=DEV)[:,None].expand_as(site).flatten()
        iy=(site//(w-8)+4).flatten();ix=(site%(w-8)+4).flatten()
        z=reps['h']
        blocks=torch.stack([z[bi,:,iy+dy,ix+dx] for dy in range(-2,3) for dx in range(-2,3)],-1)
        slot=0 if uniform else 2
        train[slot].append(blocks.reshape(-1,z.shape[1],5,5).half())
        train[slot+1].append(goal[bi,:,iy,ix])
    for _ in range(65):
        X=torch.stack([rand_patch(B[rng.randint(len(B))],32,rng) for j in range(8)]).float()/255
        collect(X,False)
    grays=torch.arange(256,device=DEV)[:,None].expand(-1,3)
    palette=[grays,grays[:80],grays,grays[:96]]
    cols=[]
    for _ in range(352):
        a=B[rng.randint(len(B))];v=a[:,rng.randint(a.shape[1]),rng.randint(a.shape[2])].clone().long()
        v[2]=v[2].clamp_max(244)
        cols.append(v)
    palette.append(torch.stack(cols))
    pal=torch.cat(palette).float()/255
    for k in range(0,len(pal),8):
        sz=[28,48,64][(k//8)%3]
        collect(pal[k:k+8,:,None,None].expand(-1,-1,sz,sz).contiguous(),True)
    for h in handles:h.remove()
    XF,YF,XN,YN=[torch.cat(s) for s in train]
    p=list(net.model[8].parameters())+list(net.model[10].parameters())
    for v in p:v.requires_grad_(True)
    opt=torch.optim.Adam(p,lr=2.5e-5)
    for step in range(2400):
        fi=torch.randint(len(XF),(768,),device=DEV);ni=torch.randint(len(XN),(512,),device=DEV)
        X=torch.cat([XF[fi],XN[ni]]).float();Y=torch.cat([YF[fi],YN[ni]])
        with torch.enable_grad():
            f=F.leaky_relu(F.conv2d(X,net.model[8].weight,net.model[8].bias),.2)
            out=F.conv2d(f,net.model[10].weight,net.model[10].bias)[:,:,0,0]
            err=(out-Y)*255
            flat=F.relu(err[:len(fi)].abs()-.26)
            # Smoothly downweight distant palette outliers; the natural-patch
            # term anchors this update to the distilled SR solution.
            loss=(flat.square()+.16).sqrt().mean()+.85*(err[len(fi):].square()+.08).sqrt().mean()
        for g in opt.param_groups:g['lr']=2e-6+2.8e-5*(1+math.cos(math.pi*step/2400))/2
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    for v in p:v.requires_grad_(False)
def run_checks():
    H,B,D,T=dataset()
    orig=R.load();edit=R.load()
    sd=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    edit.load_state_dict(sd,strict=True)
    print('parameters and schema',sum(p.numel() for p in edit.parameters()),len(sd),
          all(torch.isfinite(v).all() for v in sd.values()),flush=True)
    rng=np.random.RandomState(932)
    for label in ['full','center128','random96','random64']:
        rows=[];finite=[];perfect=[]
        for i in range(34,50):
            hh,ww=B[i].shape[1:];rs=[]
            count=4 if label.startswith('random') else 1
            for _ in range(count):
                if label=='full': y=x=0;h=hh;w=ww
                elif label=='center128':h=w=128;y=(hh-h)//2;x=(ww-w)//2
                else:
                    h=w=int(label[6:]);y=rng.randint(hh-h+1);x=rng.randint(ww-w+1)
                truth=H[i][:,4*y:4*(y+h),4*x:4*(x+w)].float()/255
                val=[]
                for a in [B[i],D[i]]:
                    v=a[:,y:y+h,x:x+w][None].float()/255
                    val.extend([R.psnr_y(n(v)[0],truth) for n in (orig,edit)])
                if np.isfinite(val[0]) and np.isfinite(val[1]):
                    finite.append(val[1]-val[0])
                else:
                    perfect.append((i,np.isinf(val[0]).item(),np.isinf(val[1]).item()))
                rs.append(val)
            rows.append(np.mean(rs,0))
        a=np.array(rows)
        print(label,'original edit clean / original edit modeled',a.mean(0).round(4).tolist(),
              'by-image clean',np.round(a[:,1]-a[:,0],3).tolist(),'by-image source model',np.round(a[:,3]-a[:,2],3).tolist(),flush=True)
        print('finite-only clean delta, nonfinite pairs',round(float(np.mean(finite)),4),perfect,flush=True)
    rows=[]
    for j,im in enumerate(T):
        z=im[None].float()/255
        old=orig(z)[0]
        captured={}
        def get(layer,inp,out):captured['signals']=out[0,-8:].clone()
        hook=edit.model[1].sub[21].register_forward_hook(get)
        sr=edit(z)[0];hook.remove()
        def score(o):
            x=R.to_t(degrade(R.to_img(o)))
            return float(255*(x-z[0]).abs()[:,3:-3,3:-3].mean())
        feats=captured['signals']
        rows.append([score(old),score(sr),float((feats[4]>.5).float().mean()),float((feats[6]>.5).float().mean()),
                     float(255*((sr-old)*sr.new_tensor([.299,.587,.114])[:,None,None]).sum(0).mean())])
    print('10 full targets, RGB cycle MAE old/edit, red veto coverage, blue support, Y shift',np.array(rows).round(3).tolist(),'mean',np.mean(rows,0).round(3).tolist(),flush=True)
    # Check numerical mask propagation in ordinary and simulated controls.
    for a in [B[34],D[34],B[43],T[2]]:
        z=a[None].float()/255;taps={}
        def get(layer,inp,out):taps['s']=out[:,-8:].clone()
        h=edit.model[1].sub[21].register_forward_hook(get);edit(z);h.remove()
        for c,ch,rad,th in [(4,0,252,233.5),(6,2,144,254.5)]:
            code=z[:,ch:ch+1]*255
            if c==6:code=code+(z[:,2:3]-z[:,1:2])*(255/16)
            v=(code>th).float()
            v=F.max_pool2d(F.max_pool2d(v,(1,rad*2+1),1,(0,rad)),(rad*2+1,1),1,(rad,0))
            print('mask mismatch',c,float(((taps['s'][:,c:c+1]>.5)!=v.bool()).float().mean()))
def main():
    H,B,D,T=dataset()
    local=learn_risk(H,B,D,T)
    teacher=R.load()
    side=make_side(local)
    core,specs=prune(teacher,side,B,D,T)
    destination='submission/edited.pt'
    # Preserve an existing result during a repeated run. On a fresh case the
    # first usable state is written directly to the submission directory.
    checkpoint_path='work/in_progress.pt' if Path(destination).exists() else destination
    def checkpoint(model,step):
        R.save(fuse(model,specs,side),checkpoint_path)
    base_fit(core,teacher,H,B,D,T,checkpoint)
    local=calibrate_flat_evidence(local,B,D)
    calibrate_sr(core,teacher,H,B,D,T)
    side=make_side(local)
    assembled=fuse(core,specs,side)
    fit_output_head(core,assembled,specs,B[:34])
    final=fuse(core,specs,side)
    R.save(final,destination)
    if checkpoint_path!=destination:
        Path(checkpoint_path).unlink(missing_ok=True)
    print('Saved the rebuilt state dictionary.',flush=True)


if __name__=='__main__':
    main()
    run_checks()

