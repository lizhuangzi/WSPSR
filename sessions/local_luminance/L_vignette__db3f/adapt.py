import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import resolve as R
from degrade import degrade, _reduce

# The first 18 RRDBs carry four distances to the image boundary.
DEPTH = 18
RATE = .92
UNIT = 1.0/256
DEVICE = 'cuda'
GATE_THRESHOLD, GATE_WIDTH, GATE_STRENGTH = .55,.30,1.
CHECKPOINT = 'work/learning.pt'
PROGRESS = 'work/adaptation.json'
OUTPUT = 'submission/edited.pt'


def conv(rdb, i):
    layer = getattr(rdb, 'conv'+str(i))
    return layer if isinstance(layer, torch.nn.Conv2d) else layer[0]


def blocks(net):
    return list(net.model[1].sub[:23])


def rdbs(block):
    return [block.RDB1, block.RDB2, block.RDB3]


def gram(x):
    return x.T @ x


def calibration(net, hs):
    # All five convolutions in an RDB see prefixes of the input to conv5.
    rng = np.random.RandomState(302)
    stats = {}
    handles = []
    def collect(key):
        def hook(module, args):
            z = args[0].permute(0,2,3,1).reshape(-1,args[0].shape[1])[::5].float()
            g = gram(z)
            if key in stats:
                stats[key].add_(g)
            else:
                stats[key] = g
        return hook
    for i, block in enumerate(blocks(net)):
        for j, rdb in enumerate(rdbs(block)):
            handles.append(conv(rdb,5).register_forward_pre_hook(collect((i,j))))
    handles.append(net.model[1].sub[23].register_forward_pre_hook(collect('trunk')))
    imgs = []
    for h in hs[:28]:
        a=R.to_t(R.bicubic(h))
        for _ in range(2):
            y,x=[rng.randint(n-32+1) for n in a.shape[1:]]
            imgs.append(a[:,y:y+32,x:x+32])
    for group in torch.stack(imgs).split(7):
        net(group)
    for handle in handles:
        handle.remove()
    return stats


def regularize(g):
    base=g.diag().clamp_min(g.diag().mean()*1e-5)
    return g+torch.diag(base*1e-4)


def unique_cost(g):
    # Unexplained energy when each feature is predicted from its peers.
    g=g.double()
    return 1/torch.linalg.inv(regularize(g)).diag().clamp_min(1e-14)


def fold(layer, g, removed):
    k=layer.in_channels
    g=g[:k,:k].double()
    rem=list(removed)
    if not rem:
        return
    keep=[i for i in range(k) if i not in rem]
    mapping=torch.linalg.solve(regularize(g[keep][:,keep]),g[keep][:,rem])
    weight=layer.weight
    delta=torch.einsum('orhw,kr->okhw',weight[:,rem].double(),mapping)
    weight[:,keep]+=delta.to(weight.dtype)
    weight[:,rem]=0


def prepare(net, hs):
    stats=calibration(net,hs)
    costs=[]
    for i in range(23):
        rdb=rdbs(blocks(net)[i])[0]
        g=stats[i,0][:64,:64]
        c=unique_cost(g)*conv(rdb,1).weight.square().sum((0,2,3))
        costs.append(c/c.mean())
    lanes=torch.stack(costs).mean(0).argsort()[:8].tolist()
    inner=[]
    net.model[0].weight[lanes]=0
    net.model[0].bias[lanes]=0
    for i, block in enumerate(blocks(net)):
        row=[]
        for j,rdb in enumerate(rdbs(block)):
            g=stats[i,j]
            removed=lanes.copy()
            shifts=[]
            for l in range(1,6):
                c=conv(rdb,l)
                fold(c,g,removed)
                if l<5:
                    if i<DEPTH:
                        lo=64+(l-1)*32
                        cost=unique_cost(g[:lo+32,:lo+32])[lo:]
                        incoming=conv(rdb,5).weight[:,lo:lo+32].square().sum((0,2,3))
                        idx=(cost*incoming).argsort()[:4].tolist()
                        c.weight[idx]=0
                        c.bias[idx]=0
                        removed.extend(lo+k for k in idx)
                        shifts.append(idx)
                else:
                    c.weight[lanes]=0
                    c.bias[lanes]=0
            row.append(shifts)
        inner.append(row)
    fold(net.model[1].sub[23],stats['trunk'],lanes)
    # The trunk output is dense. The short skip lost eight original head features.
    return lanes,inner


def install(net,lanes,inner):
    pos,carry=lanes[:4],lanes[4:]
    # Keep the calibrated image subspace independent of the position calculation.
    net.model[0].weight[lanes]=0
    net.model[0].bias[lanes]=0
    offsets=[(1,0),(1,2),(0,1),(2,1)]
    for i,block in enumerate(blocks(net)[:DEPTH]):
        for j,rdb in enumerate(rdbs(block)):
            inp=pos
            forbidden=lanes.copy()
            for l in range(1,6):
                layer=conv(rdb,l)
                w,b=layer.weight,layer.bias
                w[:,forbidden]=0
                out=inner[i][j][l-1] if l<5 else pos
                w[out]=0
                b[out]=0
                if l==5:
                    w[carry]=0
                    b[carry]=0
                gain=1 if l<5 else (25 if j==2 else 5)
                for k,(yy,xx) in enumerate(offsets):
                    w[out[k],inp[k],yy,xx]=gain*RATE
                    w[out[k],inp[k],1,1]+=gain*(1-RATE)
                    b[out[k]]=gain*RATE*UNIT
                    if l==5:
                        w[pos[k],pos[k],1,1]-=5
                        if j==0:
                            w[carry[k],pos[k],1,1]=5
                        if j==2:
                            w[pos[k],carry[k],1,1]=-25
                            w[carry[k],carry[k],1,1]=-5
                if l<5:
                    inp=[64+(l-1)*32+k for k in out]
                    forbidden+=inp


def lookup():
    a=np.zeros(4096,np.float32)
    for _ in range(15*DEPTH):
        a=(1-RATE)*a+RATE*np.pad(a[:-1],(1,0))+RATE*UNIT
    return torch.tensor(a,device=DEVICE)


def position(table,h,w,y,x,p,q=None):
    q=p if q is None else q
    yy=torch.arange(y,y+p,device=DEVICE)
    xx=torch.arange(x,x+q,device=DEVICE)
    # Real image boundary. Patch boundaries are handled by the training crop margin.
    ys=[table[v.clamp(0,len(table)-1)][:,None].expand(p,q) for v in (yy,h-1-yy)]
    xs=[table[v.clamp(0,len(table)-1)][None,:].expand(p,q) for v in (xx,w-1-xx)]
    return torch.stack(xs+ys)


def byte_tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to(DEVICE).permute(2,0,1)


def gain_map(h,w):
    y=torch.arange(h,device=DEVICE)-(h-1)/2
    x=torch.arange(w,device=DEVICE)-(w-1)/2
    r=4*(y[:,None]**2+x[None,:]**2)/(h*h+w*w)
    return 1-.20*r-.03*r*r


def views(hs,stage):
    rng=np.random.RandomState(651+stage)
    entries=[]
    for i,hr in enumerate(hs):
        hd,wd=hr.shape[:2]
        for size in range(4 if stage>=3 else 3):
            if size==0 or (stage>=5 and size==3 and i%3!=1):
                h,w=hd//8*8,wd//8*8
            else:
                low,high=((64 if stage>=4 else 54),150) if size==1 else (140,335)
                h=8*(rng.randint(low,min(high,hd//4)+1)//2)
                w=8*(rng.randint(low,min(high,wd//4)+1)//2)
            y=rng.randint(hd-h+1);x=rng.randint(wd-w+1)
            crop=np.ascontiguousarray(hr[y:y+h,x:x+w])
            # Include synthetic smooth surfaces and graphic edges from the training scenes.
            if size==2 and i%3!=0 and stage>0:
                t=R.to_t(crop)[None]
                if i%3==1:
                    t=F.interpolate(F.avg_pool2d(t,16,16),size=t.shape[-2:],mode='bicubic',align_corners=False)
                    if i%4==1:
                        t=t*.2+t.mean((2,3),keepdim=True)*.8
                else:
                    t=F.interpolate(F.avg_pool2d(t,8,8),size=t.shape[-2:],mode='bilinear',align_corners=False)
                    levels=5+(i%5)
                    t=(t*levels).round()/levels
                crop=R.to_img(t[0])
            if stage>=3 and size==3:
                t=R.to_t(crop)[None]
                lum=(t*t.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
                if i%4==0:
                    t=F.interpolate(F.avg_pool2d(t,8,8),size=t.shape[-2:],mode='bicubic',align_corners=False)*.70+.15
                elif i%4==1:
                    z=F.avg_pool2d(F.pad(lum,(4,4,4,4),mode='reflect'),9,1)
                    e=torch.maximum((z-z.roll(3,2)).abs(),(z-z.roll(3,3)).abs())
                    t=torch.where(e>e.quantile(.70),float(rng.uniform(.01,.25)),float(rng.uniform(.65,1))).expand_as(t)
                elif i%4==2:
                    t=lum.expand_as(t)
                else:
                    # Broad constant areas coexist with genuine texture in graphics and sky.
                    level=t.mean((2,3),keepdim=True)
                    t=torch.where(lum<lum.quantile(.55),level,t)
                crop=R.to_img(t[0])
            elif stage>=3 and size in [1,2] and i%4==0:
                t=R.to_t(crop)
                g=(t*t.new_tensor([.299,.587,.114])[:,None,None]).sum(0,keepdim=True)
                crop=R.to_img(g.expand_as(t))
            if stage>=6 and size==2 and i%4==3:
                t=R.to_t(crop)[None]
                g=(t*t.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
                g=F.avg_pool2d(F.pad(g,(3,3,3,3),mode='reflect'),7,1)
                bands=(g*float(rng.randint(4,10))).floor()
                lines=(bands!=bands.roll(1,3))|(bands!=bands.roll(1,2))
                width=int(rng.choice([1,3,5]))
                lines=F.max_pool2d(lines.float(),width,1,width//2)
                flat=(t*4).round()/4 if (i//4)%2 else torch.ones_like(t)*.95
                crop=R.to_img((flat*(1-lines)+.04*lines)[0])
            if stage>=5 and size in [1,2] and i%3!=0:
                # Vary the scene exposure before forming either observation of it.
                t=R.to_t(crop).clamp(0,1)
                t=t.pow(float(rng.uniform(.78,1.32)))
                t=t*float(rng.uniform(.72,1.37))+float(rng.uniform(-.035,.045))
                crop=R.to_img(t)
            src=_reduce(crop,1.35 if stage<2 else 1.0) if stage<=2 else degrade(crop)
            bic=R.bicubic(crop)
            entries.append((byte_tensor(crop),byte_tensor(src),byte_tensor(bic)))
    return entries


def get_batch(entries,targets,table,rng,p,b,clean_share,paired=False,physical=False):
    xs=[];ys=[];coords=[];real=[];clean=[];teacher_inputs=[];gains=[]
    for k in range(b):
        is_real=k==0 or (k==1 and b>=12)
        is_clean=(not is_real) and rng.rand()<clean_share
        if is_real:
            target=targets[rng.randint(len(targets))]
            lr,corr=target[:2]
            cue=target[2] if len(target)>2 else None
        else:
            item=entries[rng.randint(len(entries))]
            hr,src,bic=item[:3]
            cue=item[4 if is_clean else 3] if len(item)>3 else None
            lr=bic if is_clean else src
        h,w=lr.shape[1:]
        y,x=[rng.randint(n-p+1) for n in (h,w)]
        if rng.rand()<.25:
            if rng.rand()<.5:
                y=int(rng.choice([0,h-p]))
            else:
                x=int(rng.choice([0,w-p]))
        lr_patch=lr[:,y:y+p,x:x+p]
        co=position(table,h,w,y,x,p)
        if cue is not None:
            co=torch.cat([co,cue[:,y:y+p,x:x+p].float()])
        extras=list(range(4,len(co)))
        if physical:
            yy=torch.arange(y,y+p,device=DEVICE)-(h-1)/2
            xx=torch.arange(x,x+p,device=DEVICE)-(w-1)/2
            radius=4*(yy[:,None]**2+xx[None,:]**2)/(h*h+w*w)
            gain=(1-.20*radius-.03*radius**2)[None]
        if is_real:
            ref=F.interpolate(corr[None,:,y:y+p,x:x+p],scale_factor=4,mode='nearest')[0]
        else:
            ref=hr[:,4*y:4*(y+p),4*x:4*(x+p)].float()/255
        lr_patch=lr_patch.float()/255
        if paired:
            ideal_lr=corr[:,y:y+p,x:x+p] if is_real else bic[:,y:y+p,x:x+p].float()/255
        # Rotate/reflect the physical image and its coordinate anchors together.
        if rng.rand()<.5:
            if physical:gain=gain.flip([2])
            if paired:ideal_lr=ideal_lr.flip([2])
            lr_patch=lr_patch.flip([2]); ref=ref.flip([2]); co=co[[1,0,2,3]+extras].flip([2])
        if rng.rand()<.5:
            if physical:gain=gain.flip([1])
            if paired:ideal_lr=ideal_lr.flip([1])
            lr_patch=lr_patch.flip([1]); ref=ref.flip([1]); co=co[[0,1,3,2]+extras].flip([1])
        if rng.rand()<.5:
            if physical:gain=gain.transpose(1,2)
            if paired:ideal_lr=ideal_lr.transpose(1,2)
            lr_patch=lr_patch.transpose(1,2); ref=ref.transpose(1,2); co=co[[2,3,0,1]+extras].transpose(1,2)
        if physical:gains.append(gain)
        if paired:teacher_inputs.append(ideal_lr)
        xs.append(lr_patch);ys.append(ref);coords.append(co);real.append(is_real);clean.append(is_clean)
    return torch.stack(xs),torch.stack(ys),torch.stack(coords),real,clean,(torch.stack(teacher_inputs) if paired else None),(torch.stack(gains) if physical else None)


class Evidence(nn.Module):
    """A small dense readout that fits inside four existing growth convolutions."""
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList([nn.Conv2d(64+8*i,8 if i<3 else 1,3,1,1) for i in range(4)])
    def forward(self,h):
        parts=[h]
        for c in self.layers[:-1]:
            parts.append(F.leaky_relu(c(torch.cat(parts,1)),.2))
        score=self.layers[-1](torch.cat(parts,1))+.5
        return score.clamp(0,1)

def filter_bank(head):
    # Re-express the linear 3x3 head in calibrated RGB differences before fitting.
    weight=head.weight.detach().double().reshape(64,-1)
    basis=torch.cat([weight,head.bias.detach().double()[:,None]],1)
    rgb=torch.eye(27,device='cuda',dtype=torch.float64).reshape(3,3,3,27)
    lum=(rgb*rgb.new_tensor([.299,.587,.114])[:,None,None,None]).sum(0)
    rows=[rgb[c,1,1] for c in range(3)]
    for f in [lum,rgb[0],rgb[1],rgb[2]]:
        for y,x in [(0,1),(1,0),(0,0),(0,2)]:
            rows.extend([18*(f[y,x]-f[2-y,2-x]),42*(f[y,x]+f[2-y,2-x]-2*f[1,1])])
        rows.extend([36*(f[0,0]+f[2,2]-f[0,2]-f[2,0]),45*(f[1,1]-f.mean((0,1)))])
    rows=rows+rows[3:3+64-len(rows)]
    filt=torch.stack(rows)
    return F.pad(filt,(0,1))@torch.linalg.pinv(basis,rtol=1e-5)
def train_evidence(head,train,real,hold,holdreal,steps=2400):
    rng=np.random.RandomState(8659)
    torch.manual_seed(8659)
    module=Evidence().cuda().to(memory_format=torch.channels_last)
    optmat=filter_bank(head).float()
    def preprocess(h):
        return F.conv2d(h,optmat[:,:,None,None])
    optimizer=torch.optim.Adam(module.parameters(),lr=.0009,fused=True)
    def patches(n,p):
        inputs=[];labels=[]
        for k in range(n//2):
            offset=rng.randint(len(train))
            _,src,bic=train[offset]
            h,w=src.shape[-2:]
            y,x=[rng.randint(l-p+1) for l in (h,w)]
            pos=src[:,y:y+p,x:x+p]
            if rng.rand()<.25:
                a,_=real[rng.randint(len(real))]
                yy,xx=[rng.randint(l-p+1) for l in a.shape[-2:]]
                pos=a[:,yy:yy+p,xx:xx+p]
            neg=bic[:,y:y+p,x:x+p]
            if rng.rand()<.5:
                pos,neg=pos.transpose(1,2),neg.transpose(1,2)
            if rng.rand()<.5:
                pos,neg=pos.flip([2]),neg.flip([2])
            inputs.extend((pos,neg));labels.extend((1.,0.))
        return torch.stack(inputs).float()/255,torch.tensor(labels,device='cuda')
    for i in range(steps):
        x,l=patches(32,48)
        # Contrast and colour are nuisance variables for the domain classifier.
        if i%3==1:
            gain=torch.empty(len(x),3,1,1,device='cuda').uniform_(.77,1.25)
            bias=torch.empty(len(x),3,1,1,device='cuda').uniform_(-.05,.05)
            x=(gain*x+bias).clamp(0,1)
        h=preprocess(head(x.contiguous(memory_format=torch.channels_last))).detach()
        with torch.enable_grad():
            logits=module(h)[:,:,4:-4,4:-4].mean((1,2,3))
            loss=F.binary_cross_entropy_with_logits((logits-.5)*9,l)
            loss+=.4*F.softplus(2-12*(logits[::2]-logits[1::2])).mean()
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        if i in [steps//2-1,steps-1]:
            print('cue fit',i+1,round(loss.item(),3),flush=True)
    # Absorb the fixed change of basis into each dense convolution.
    for layer in module.layers:
        w=layer.weight[:,:64].double()
        layer.weight[:,:64]=torch.einsum('ikhw,kj->ijhw',w,optmat.double()).float()
    def summarize(ims):
        vals=[]
        for a in ims:
            h=head(R.to_t(a)[None].contiguous(memory_format=torch.channels_last))
            f=module(h)[0,0]
            if not torch.isfinite(f).all():raise ValueError('nonfinite domain prediction')
            vals.append(float(f[4:-4,4:-4].mean()))
        return np.array(vals)
    pos=summarize([degrade(h) for h in hold]);neg=summarize([R.bicubic(h) for h in hold]);rr=summarize(holdreal)
    print('held-out mixed-scene cue: modeled / clean / actual',np.round(pos,2),np.round(neg,2),np.round(rr,2),'AUC',float((pos[:,None]>neg[None,:]).mean()),flush=True)
    return module


# Integer displacements accumulated by each block as a sequence of 15 unit shifts.
DIRECTIONS=[(0,-15),(0,13),(-15,0),(14,0),(-14,-12),(11,15),(12,-15),(-11,13),
            (0,-11),(0,15),(-12,0),(13,0),(15,13),(-15,-11),(-14,10),(12,-15),(2,1)]


def prune_domain(net,lanes,inner):
    # Allocate one additional residual channel and a narrow transport path.
    # Fold the new missing features into the retained filters using their measured covariances.
    st=calibration(net,R.fit_hr(28))
    costs=[]
    for i in range(DEPTH):
        g=st[i,0][:64,:64]
        c=unique_cost(g)*conv(rdbs(blocks(net)[i])[0],1).weight.square().sum((0,2,3))
        costs.append(c/c.mean().clamp_min(1e-12))
    cost=torch.stack(costs).mean(0)
    cost[lanes]=torch.inf
    m=int(cost.argmin())
    net.model[0].weight[m]=0
    net.model[0].bias[m]=0
    aux=[]
    for i,block in enumerate(blocks(net)[:DEPTH]):
        row=[]
        for j,rdb in enumerate(rdbs(block)):
            g=st[i,j]
            removed=[m]
            new=[]
            for l in range(1,6):
                c=conv(rdb,l)
                fold(c,g,removed)
                if l==5:
                    c.weight[m]=0;c.bias[m]=0
                else:
                    lo=64+(l-1)*32
                    cost=unique_cost(g[:lo+32,:lo+32])[lo:]*conv(rdb,5).weight[:,lo:lo+32].square().sum((0,2,3))
                    cost[inner[i][j][l-1]]=torch.inf
                    count=(8 if l<4 else 2) if i==0 and j==0 else 1
                    idx=cost.argsort()[:count].tolist()
                    c.weight[idx]=0;c.bias[idx]=0
                    removed.extend(lo+k for k in idx)
                    new.append(idx)
            row.append(new)
        aux.append(row)
    return m,aux


def move_field(t,dy,dx):
    p=F.pad(t,(max(-dx,0),max(dx,0),max(-dy,0),max(dy,0)))
    y=max(0,dy);x=max(0,dx)
    return p[...,y:y+t.shape[-2],x:x+t.shape[-1]]


def install_domain(net,m,aux,detector):
    for i,block in enumerate(blocks(net)[:DEPTH]):
        for j,rdb in enumerate(rdbs(block)):
            incoming=[m]
            inputs=list(range(64))
            for l in range(1,6):
                c=conv(rdb,l);w,b=c.weight,c.bias
                idx=aux[i][j][l-1] if l<5 else [m]
                w[idx]=0;b[idx]=0
                if i==0 and j==0:
                    if l<=4:
                        readout=detector.layers[l-1]
                        for o,k in enumerate(idx):
                            z=0 if l==4 else o
                            w[k,inputs]=readout.weight[z]
                            b[k]=readout.bias[z]+((.5-o) if l==4 else 0)
                    else:
                        scale=25/(2**len(DIRECTIONS))/.8
                        w[m,incoming[0],1,1]=scale
                        w[m,incoming[1],1,1]=-scale
                        b[m]=-.2*scale
                elif i>0:
                    dy,dx=DIRECTIONS[i-1]
                    step=j*5+l
                    oy=int(np.sign(dy)) if step<=abs(dy) else 0
                    ox=int(np.sign(dx)) if step<=abs(dx) else 0
                    factor=1 if l<5 else (25 if j==2 else 5)
                    w[idx[0],incoming[0],1+oy,1+ox]=factor
                    if l==5:w[m,m,1,1]-=5
                if l<5:
                    incoming=[64+(l-1)*32+k for k in idx]
                    inputs+=incoming



def prune_wide(net,inner,aux):
    stats=calibration(net,R.fit_hr(28))
    extra=[]
    for i,block in enumerate(blocks(net)[:DEPTH]):
        row=[]
        for j,rdb in enumerate(rdbs(block)):
            removed=[]
            layers=[]
            for l in range(1,6):
                c=conv(rdb,l);g=stats[i,j]
                fold(c,g,removed)
                if l<5:
                    if i in [0,9,17]:
                        layers.append([])
                        continue
                    lo=64+(l-1)*32
                    cost=unique_cost(g[:lo+32,:lo+32])[lo:]*conv(rdb,5).weight[:,lo:lo+32].square().sum((0,2,3))
                    cost[inner[i][j][l-1]+aux[i][j][l-1]]=torch.inf
                    idx=cost.argsort()[:2].tolist()
                    c.weight[idx]=0;c.bias[idx]=0
                    removed.extend(lo+k for k in idx)
                    layers.append(idx)
            row.append(layers)
        extra.append(row)
    return extra


def wide_pool(e):
    t=e
    for vertical in [False,True]:
        neg,pos=t,t
        total=torch.zeros_like(t)
        for _ in range(8):
            total+=(neg+pos)/16
            neg=move_field(neg,-12 if vertical else 0,0 if vertical else -12)
            pos=move_field(pos,12 if vertical else 0,0 if vertical else 12)
        t=total
    return t


def cues(head,detector,x,wide=False,bound=None,posterior=None):
    if posterior is not None:
        base,inputs=context_inputs(head,detector,x,bound)
        return torch.cat([base,(.5+posterior(inputs)/8).clamp(0,1)],1)
    e=detector(head(x.contiguous(memory_format=torch.channels_last)))
    f=e
    for dy,dx in DIRECTIONS:f=(f+move_field(f,dy,dx))*.5
    if bound is not None:
        field,value=support_features(x,e,bound)
        return torch.cat([f,field,value],1)
    return torch.cat([f,wide_pool(e)],1) if wide else f


def install_wide(net,lanes,inner,m,extra,diagonal=False):
    pos=lanes[:4];a,b,total,unused=lanes[4:]
    offsets=[(1,0),(1,2),(0,1),(2,1)]
    polys=[[.25,0,.25,0,.25],[1,0,-1,0,1],[-20,0,0,0,20]]
    for i,block in enumerate(blocks(net)[:DEPTH]):
        for j,rdb in enumerate(rdbs(block)):
            last=conv(rdb,5)
            last.weight[lanes]=0;last.bias[lanes]=0
            # Three fourth-degree polynomials compose to 5*(shift^12 - identity).
            # The outer residual then implements shift^12 exactly.
            axes=offsets.copy()
            index=pos.copy()
            grow=[o.copy() for o in inner[i][j]]
            if i not in [0,9,17]:
                if diagonal:axes+=([(0,0),(2,2)] if i<=8 else [(0,2),(2,0)])
                else:axes+=([(1,0),(1,2)] if i<=8 else [(0,1),(2,1)])
                index+=[a,b]
                grow=[x+y for x,y in zip(grow,extra[i][j])]
            prev=index
            for l in range(1,5):
                k=conv(rdb,l);out=grow[l-1]
                k.weight[out]=0;k.bias[out]=0
                for v,(yy,xx) in enumerate(axes):
                    k.weight[out[v],prev[v],yy,xx]=1
                    if v<4:k.bias[out[v]]=UNIT*(1 if j==0 else .75)
                prev=[64+(l-1)*32+v for v in out]
            for v,idx in enumerate(index):
                last.weight[idx,idx,1,1]=5*(polys[j][0]-1)
                for l in range(1,5):
                    last.weight[idx,64+(l-1)*32+grow[l-1][v],1,1]=5*polys[j][l]
            if i==0 and j==0:
                for v in [a,b]:
                    last.weight[v]=last.weight[m]*(2**len(DIRECTIONS))
                    last.bias[v]=last.bias[m]*(2**len(DIRECTIONS))
            elif i==9 and j==2:
                for v in [a,b]:
                    last.weight[v,total,1,1]=25
                    last.weight[v,v,1,1]=-30
                last.weight[total,total,1,1]=-30
            elif i not in [0,9]:
                if j==0:
                    last.weight[total,total,1,1]=-5
                    last.weight[total,a,1,1]=5/16
                    last.weight[total,b,1,1]=5/16
                if j==2:
                    last.weight[total,total,1,1]=20
                    if i==17:
                        last.weight[a,a,1,1]=-30
                        last.weight[b,b,1,1]=-30



class Ceiling(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList([nn.Conv2d(4,12,1),nn.Conv2d(12,8,1),nn.Conv2d(8,1,1)])
    def forward(self,x):
        for layer in self.layers[:-1]:
            x=F.leaky_relu(layer(x),.2)
        return self.layers[-1](x)+.95


def fit_ceiling():
    # Fit a conservative white limit from the coordinates available halfway down the trunk.
    torch.manual_seed(3559)
    model=Ceiling().cuda()
    opt=torch.optim.Adam(model.parameters(),lr=.002,fused=True)
    for i in range(1600):
        w=torch.randint(48,620,(4096,),device=DEVICE)
        h=(w*torch.empty(4096,device=DEVICE).uniform_(.40,1.)).round().clamp_min(32)
        if i%3==0:
            w=w.fill_(510)
            h=torch.empty_like(h).uniform_(245,510).round()
        if i%2:w,h=h,w
        x=(torch.rand(4096,device=DEVICE)*w).floor()
        y=(torch.rand(4096,device=DEVICE)*h).floor()
        q=torch.stack([x+1,w-x,y+1,h-y]).clamp(max=108)*UNIT
        s=((2*x-w+1)**2+(2*y-h+1)**2)/(w*w+h*h)
        g=1-.2*s-.03*s*s
        with torch.enable_grad():
            gap=g-model(q[None,:,:,None]).flatten()
            loss=torch.maximum(.91*gap,-.09*gap).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    for p in model.parameters():p.requires_grad_(False)
    return model


def support_features(x,e,bound,diagonal=False):
    h,w=x.shape[-2:]
    tab=torch.arange(1,max(h,w)+2,device=DEVICE).clamp(max=108).float()*UNIT
    co=position(tab,h,w,0,0,h,w)
    peak=x.amax(1,keepdim=True)
    flag=12*(peak-bound(co[None])-.008).relu()
    high=(peak-.978).relu()/.022
    def spread(t,vertical):
        neg,pos=t,t
        z=torch.zeros_like(t)
        for _ in range(8):
            z+=(neg+pos)/16
            dy,dx=((12,-12) if vertical else (12,12)) if diagonal else ((12,0) if vertical else (0,12))
            neg=move_field(neg,-dy,-dx)
            pos=move_field(pos,dy,dx)
        return z
    horizontal=spread(1-e+6*high,False)
    wide=1-spread(horizontal+4*flag,True)
    return wide,peak+3*flag


def prune_support(net,inner,aux):
    st=calibration(net,R.fit_hr(28))
    result={}
    for i,counts in [(0,[2,2,1,2]),(9,[12,8,2,1])]:
        rdb=rdbs(blocks(net)[i])[0];g=st[i,0];removed=[];rows=[]
        for l in range(1,6):
            c=conv(rdb,l)
            fold(c,g,removed)
            if l==5:continue
            lo=64+(l-1)*32
            cost=unique_cost(g[:lo+32,:lo+32])[lo:]*conv(rdb,5).weight[:,lo:lo+32].square().sum((0,2,3))
            cost[inner[i][0][l-1]+aux[i][0][l-1]]=torch.inf
            idx=cost.argsort()[:counts[l-1]].tolist()
            c.weight[idx]=0;c.bias[idx]=0
            removed.extend(lo+k for k in idx)
            rows.append(idx)
        result[str(i)]=rows
    return result


def install_support(net,lanes,m,slots,bound,stable_high=False):
    a,b,total,d=lanes[4:]
    raw=filter_bank(net.model[0])[:3].to(torch.float32)
    r=rdbs(blocks(net)[0])[0]
    idx=slots['0']
    for l,row in enumerate(idx,1):
        c=conv(r,l);c.weight[row]=0;c.bias[row]=0
    g0,g1,g2,g3=[[64+32*l+k for k in row] for l,row in enumerate(idx)]
    c=conv(r,1)
    c.weight[idx[0][0],:64,1,1]=raw[0]-raw[1]
    c.weight[idx[0][1],:64,1,1]=raw[1]-raw[0]
    c=conv(r,2)
    for k,sgn in zip(idx[1],[1,-1]):
        c.weight[k,:64,1,1]=sgn*(raw[1]-raw[2])
        c.weight[k,g0[0],1,1]=sgn/.96
        c.weight[k,g0[1],1,1]=sgn*.2/.96
    c=conv(r,3);k=idx[2][0]
    c.weight[k,:64,1,1]=raw[2]
    c.weight[k,g1[0],1,1]=1/.96;c.weight[k,g1[1],1,1]=.2/.96
    c=conv(r,4)
    for k,sgn in zip(idx[3],[1,-1]):
        c.weight[k,g2[0],1,1]=sgn;c.bias[k]=-.978*sgn
    c=conv(r,5)
    c.weight[d]=0;c.bias[d]=0;c.weight[d,g2[0],1,1]=25
    if stable_high:
        # A second leaky nonlinearity reduces cancellation in dark half-precision features.
        conv(r,3).bias[idx[2][0]]=-.978
        conv(r,4).bias[idx[3]]=0
        c.weight[d]=0
        c.weight[d,:64,1,1]=25*raw[2]
        c.weight[d,g1[0],1,1]=25/.96;c.weight[d,g1[1],1,1]=25*.2/.96
    for v in [a,b]:
        c.weight[v]=-c.weight[m]*(2**len(DIRECTIONS))
        c.bias[v]=25-c.bias[m]*(2**len(DIRECTIONS))
        c.weight[v,g3[0],1,1]+=25*6/(.96*.022)
        c.weight[v,g3[1],1,1]+=25*6*.2/(.96*.022)
    for i in range(1,DEPTH):
        r3=rdbs(blocks(net)[i])[2]
        conv(r3,5).weight[d,d,1,1]=-5
    # At block 9 the position lanes still encode up to 108 pixels of border distance.
    r=rdbs(blocks(net)[9])[0];idx=slots['9'];prev=lanes[:4]
    for l in range(1,5):
        c=conv(r,l);row=idx[l-1];c.weight[row]=0;c.bias[row]=0
        if l<=2:
            for j,k in enumerate(row):
                c.weight[k,prev,1,1]=bound.layers[l-1].weight[j,:,0,0]
                c.bias[k]=bound.layers[l-1].bias[j]
        elif l==3:
            for k,sgn in zip(row,[1,-1]):
                c.weight[k,prev,1,1]=-sgn*bound.layers[2].weight[0,:,0,0]
                c.weight[k,d,1,1]=sgn
                c.bias[k]=-sgn*(bound.layers[2].bias[0]+.958)
        else:
            c.weight[row[0],prev[0],1,1]=12/.96
            c.weight[row[0],prev[1],1,1]=12*.2/.96
        prev=[64+(l-1)*32+k for k in row]
    c=conv(r,5);c.weight[d]=0;c.bias[d]=0
    c.weight[d,d,1,1]=-5;c.weight[d,prev[0],1,1]=5
    c=conv(rdbs(blocks(net)[9])[2],5)
    for v in [a,b]:c.weight[v,d,1,1]=25*4
    c.weight[d,d,1,1]=5*(15-1)
    # Return one minus the global clean-evidence average in the last accumulation.
    c=conv(rdbs(blocks(net)[17])[0],5)
    c.weight[total,total,1,1]=-15
    c.weight[total,a,1,1]=-5/16;c.weight[total,b,1,1]=-5/16
    c.bias[total]=5



class Posterior(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList([nn.Conv2d(7,16,1),nn.Conv2d(16,12,1),nn.Conv2d(12,8,1),nn.Conv2d(8,1,1)])
    def forward(self,x):
        for c in self.layers[:-1]:x=F.leaky_relu(c(x),.2)
        return self.layers[-1](x)


def context_inputs(head,detector,x,bound):
    e=detector(head(x.contiguous(memory_format=torch.channels_last)))
    local=e
    for dy,dx in DIRECTIONS[:-1]:local=(local+move_field(local,dy,dx))*.5
    dy,dx=DIRECTIONS[-1]
    fin=(local+move_field(local,dy,dx))*.5
    field,value=support_features(x,e,bound,diagonal=True)
    h,w=x.shape[-2:]
    t=torch.arange(1,max(h,w)+2,device=DEVICE).clamp(max=204).float()*UNIT
    coords=position(t,h,w,0,0,h,w)[None]
    return torch.cat([fin,field,value],1),torch.cat([coords,local,field,value],1)


def fit_posterior(head,detector,bound,entries,targets):
    torch.manual_seed(3391)
    xs=[];ys=[];ws=[]
    def sample(im,label,count,weight):
        _,inp=context_inputs(head,detector,im[None].float()/255,bound)
        pts=inp[0].reshape(7,-1)
        ix=torch.randint(pts.shape[1],(count,),device=DEVICE)
        xs.append(pts[:,ix].T);ys.append(torch.full((count,),label,device=DEVICE))
        ws.append(torch.full((count,),weight,device=DEVICE))
    for hr,s,b,*_ in entries:
        sample(s,1.,640,1.)
        sample(b,0.,640,1.)
    for s,_ in targets[:15]:sample(s,1.,1200,1.)
    x=torch.cat(xs);y=torch.cat(ys);weights=torch.cat(ws)
    model=Posterior().cuda()
    opt=torch.optim.Adam(model.parameters(),lr=.0025,fused=True)
    for it in range(1800):
        ix=torch.randint(len(x),(1536,),device=DEVICE)
        z=x[ix]+torch.randn_like(x[ix])*.006
        with torch.enable_grad():
            logits=model(z.T[None,:,:,None]).ravel()
            loss=F.binary_cross_entropy_with_logits(logits,y[ix],weight=weights[ix])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    for p in model.parameters():p.requires_grad_(False)
    with torch.no_grad():
        pred=model(x[::5].T[None,:,:,None]).ravel()>0
        print('domain readout fitting sensitivity/specificity',float(pred[y[::5]==1].float().mean()),float((~pred[y[::5]==0]).float().mean()),flush=True)
    return model


def posterior_slots(net,inner,aux):
    st=calibration(net,R.fit_hr(28))
    r=rdbs(blocks(net)[17])[0];g=st[17,0];rem=[];rows=[]
    for l,n in enumerate([16,12,8,2,0],1):
        c=conv(r,l);fold(c,g,rem)
        if l==5:break
        lo=64+(l-1)*32
        cost=unique_cost(g[:lo+32,:lo+32])[lo:]*conv(r,5).weight[:,lo:lo+32].square().sum((0,2,3))
        cost[inner[17][0][l-1]+aux[17][0][l-1]]=torch.inf
        idx=cost.argsort()[:n].tolist();rows.append(idx)
        c.weight[idx]=0;c.bias[idx]=0
        rem.extend(lo+k for k in idx)
    return rows


def install_posterior(net,lanes,m,slots,posterior):
    a,b,total,d=lanes[4:]
    r=rdbs(blocks(net)[17])[0];prev=None
    for l,row in enumerate(slots,1):
        c=conv(r,l);c.weight[row]=0;c.bias[row]=0
        src=posterior.layers[l-1]
        if l==1:
            for j,k in enumerate(row):
                w=src.weight[j,:,0,0]
                c.weight[k,lanes[:4],1,1]=w[:4]
                c.weight[k,m,1,1]=2*w[4]
                c.weight[k,total,1,1]=-w[5]
                c.weight[k,a,1,1]=-w[5]/16;c.weight[k,b,1,1]=-w[5]/16
                c.weight[k,d,1,1]=w[6]
                c.bias[k]=src.bias[j]+w[5]
        elif l<4:
            for j,k in enumerate(row):
                c.weight[k,prev,1,1]=src.weight[j,:,0,0];c.bias[k]=src.bias[j]
        else:
            for j,k in enumerate(row):
                c.weight[k,prev,1,1]=src.weight[0,:,0,0]/8
                c.bias[k]=src.bias[0]/8+.5-j
        prev=[64+(l-1)*32+k for k in row]
    c=conv(r,5);c.weight[a]=0;c.bias[a]=-.2*25/.8
    c.weight[a,a,1,1]=-30
    c.weight[a,prev[0],1,1]=25/.8;c.weight[a,prev[1],1,1]=-25/.8
    c=conv(rdbs(blocks(net)[17])[2],5)
    c.weight[a]=0;c.bias[a]=0



def output_loss(out,ref,num_real,clean,stage):
    # Avoid training on invented target HR details. Invert only source low frequencies.
    trim=12
    err=(out-ref)[:,:,trim:-trim,trim:-trim]
    w=out.new_tensor([.299,.587,.114])[None,:,None,None]
    err_y=(err*w).sum(1,keepdim=True)
    realerr=F.avg_pool2d(err[:num_real],20,8)
    real_loss=(realerr.square()+1e-5).sqrt().mean()
    yerr=err_y[num_real:]
    color=err[num_real:]
    # Patch-level RMSE keeps the gain error important in both textured and smooth areas.
    luma=(yerr.square().mean((1,2,3))+1.5e-5).sqrt()
    rgb=(color.square()+2.5e-5).sqrt().mean((1,2,3))
    loss=.70*luma+.30*rgb
    importance=loss.new_tensor([1.30 if c else 1.0 for c in clean[num_real:]])
    if stage:
        luminance=(ref[num_real:]*w).sum(1,keepdim=True)
        flat=F.avg_pool2d(luminance,4,4)
        difficulty=(luminance-flat.repeat_interleave(4,2).repeat_interleave(4,3)).square().mean((1,2,3)).sqrt()
        weights=(.035/(difficulty+.003)).pow(.78).clamp(.65,5.5)
        clean_mask=loss.new_tensor(clean[num_real:])
        if stage>=3:
            weights=(.042/(difficulty+.0025)).pow(.92).clamp(.65,11.)
        importance=(1-clean_mask)+clean_mask*weights*(1.75 if stage>=3 else 1.5)
    if stage>=3:
        low=F.avg_pool2d(yerr,16,8).abs().mean((1,2,3))
        loss=loss+.65*clean_mask*low
    return (loss*importance).mean()+.13*real_loss


def clean_regret(out,gt,teacher,x,clean,teacher_x=None,real=None):
    indices=[i for i,v in enumerate(clean) if v]
    if not indices:
        return out.new_zeros(())
    # Match the actual clean constraint. Easy regions have very little error budget.
    with torch.no_grad(), torch.autocast('cuda',enabled=False):
        if teacher_x is None:
            ref=teacher(x[indices].float().contiguous(memory_format=torch.channels_last)).clamp(0,1)
        else:
            ideal=teacher(teacher_x.float().contiguous(memory_format=torch.channels_last)).clamp(0,1)
            ref=ideal[indices]
    w=out.new_tensor([.299,.587,.114])[None,:,None,None]
    target=(gt[indices]*w).sum(1,keepdim=True)[:,:,16:-16,16:-16]
    before=(ref*w).sum(1,keepdim=True)[:,:,16:-16,16:-16]
    after=(out[indices].clamp(0,1)*w).sum(1,keepdim=True)[:,:,16:-16,16:-16]
    base=((before-target).square().mean((1,2,3))+1e-7).sqrt()
    err=((after-target).square().mean((1,2,3))+1e-7).sqrt()
    over=F.relu(err-1.035*base-.00035)/(base+.0015)
    drift=F.avg_pool2d(after-before,16,8).abs().mean((1,2,3))/(base+.002)
    if teacher_x is None:return .025*over.mean()+.008*drift.mean()
    # Bicubic teacher pairs supply a learned detail target independent of the degradation.
    difference=(out.clamp(0,1)-ideal)[:,:,16:-16,16:-16]
    local=F.avg_pool2d(difference,5,1,2)
    high=(difference-local)[:,:,3:-3,3:-3].abs().mean((1,2,3))
    reliability=high.new_tensor([.15 if r else 1. for r in real])
    imitate=difference[indices].abs().mean()
    return .045*over.mean()+.016*drift.mean()+.8*imitate+.65*(high*reliability).mean()


def validate(net,hs,lanes,table,buffer,baseline=None,detector=None,legacy=False,stage=3,whole=False,bound=None,posterior=None):
    # Average square error over four disjoint tiles per image, then compute image PSNR.
    scores=[]
    for i,h0 in enumerate(hs):
        h0=h0[:h0.shape[0]//8*8,:h0.shape[1]//8*8]
        if i%2 and not whole:
            rh=min(h0.shape[0],(112+i*6)*4)//8*8
            rw=min(h0.shape[1],(152+i*9)*4)//8*8
            h0=np.ascontiguousarray(h0[24:rh,24:rw])
        hr=R.to_t(h0)
        pair=[_reduce(h0,1.35) if legacy else (_reduce(h0,1.) if stage==2 else degrade(h0)),R.bicubic(h0)]
        score=[]
        for a in pair:
            x=R.to_t(a);h,w=x.shape[-2:]
            patch=min(82,h//2,w//2)
            loc=[(0,0),(h-patch,w-patch),(h//2-patch//2,w//2-patch//2),((h-patch)//3,2*(w-patch)//3)]
            cue=None if detector is None else cues(net.model[0],detector,x[None],stage>=3,bound,posterior)[0]
            if whole:
                buffer[0]=position(table,h,w,0,0,h,w)[None]
                if cue is not None:buffer[0]=torch.cat([buffer[0],cue[None]],1)
                score.append(R.psnr_y(net(x[None])[0],hr))
                continue
            vals=[]
            for y,xx in loc:
                buffer[0]=position(table,h,w,y,xx,patch)[None]
                if cue is not None:
                    buffer[0]=torch.cat([buffer[0],cue[None,:,y:y+patch,xx:xx+patch]],1)
                sr=net(x[None,:,y:y+patch,xx:xx+patch])[0]
                gt=hr[:,4*y:4*(y+patch),4*xx:4*(xx+patch)]
                vals.append(10**(-R.psnr_y(sr,gt,border=20)/10))
            score.append(-10*np.log10(np.mean(vals)))
        scores.append(score)
    buffer[0]=None
    scores=np.array(scores)
    if baseline is not None:
        d=scores-baseline
        print('validation mean gain source,bicubic',np.round(d.mean(0),3),'bicubic by image',np.round(d[:,1],2),flush=True)
    return scores


def polish_tradeoff(state):
    version=state['stage']-1
    if version<3:return
    net=R.load()
    net.load_state_dict(torch.load(CHECKPOINT,map_location='cpu',weights_only=True))
    teacher=R.load().to(memory_format=torch.channels_last)
    decoder=Evidence().cuda()
    decoder.load_state_dict(torch.load('work/detector3.pt',map_location=DEVICE,weights_only=True))
    bound=None;posterior=None
    lanes=state['lanes'];indices=lanes[:4]+[state['domain_lane'],lanes[6]]
    if version>=4:
        bound=Ceiling().cuda()
        bound.load_state_dict(torch.load('work/ceiling.pt',map_location=DEVICE,weights_only=True))
        indices+=[lanes[7]]
    if version>=5:
        posterior=Posterior().cuda()
        posterior.load_state_dict(torch.load('work/posterior.pt',map_location=DEVICE,weights_only=True))
        indices+=[lanes[4]]
    # Compare the constrained checkpoint with interpolations from the final trained
    # endpoint. A source-rich endpoint can have a better nearby feasible solution.
    install(net,lanes,state['inner'])
    install_domain(net,state['domain_lane'],state['domain_aux'],decoder)
    install_wide(net,lanes,state['inner'],state['domain_lane'],state['wide_aux'],version>=5)
    if version>=4:
        install_support(net,lanes,state['domain_lane'],state['support_slots'],bound,version>=6)
    if version>=5:install_posterior(net,lanes,state['domain_lane'],state['posterior_slots'],posterior)
    table=torch.arange(1,4097,device=DEVICE).clamp(max=12*DEPTH).float()*UNIT
    hs=R.fit_hr();entries=views(hs[:38],9);val=hs[38:]
    def make_map(x):
        return cues(net.model[0],decoder,x[None].float()/255,True,bound,posterior)[0].half()
    entries=[(hr,s,b,make_map(s),make_map(b)) for hr,s,b in entries]
    targets=[]
    for a in R.targets():
        x=byte_tensor(a)
        targets.append((x,(x.float()/255/gain_map(*x.shape[-2:])).clamp(0,1),make_map(x)))
    buf=[None]
    def inject(module,args,out):
        result=out.clone();result[:,indices]=buf[0].to(out.dtype);return result
    handle=blocks(net)[DEPTH-1].register_forward_hook(inject)
    def check(whole):
        baseline=np.array(state['whole_base' if whole else 'base'])
        res=validate(net,val,lanes,table,buf,baseline,decoder,stage=version,whole=whole,bound=bound,posterior=posterior)
        return (res-baseline).mean(0)
    start_full=check(True);start_tile=check(False)
    clean_anchor=start_full[1]<-.55
    params=[]
    for block in blocks(net)[DEPTH:]:params+=list(block.parameters())
    for layer in [net.model[1].sub[23],net.model[3],net.model[6],net.model[8],net.model[10]]:
        params+=list(layer.parameters())
    for p in params:p.requires_grad_(True)
    start=[p.detach().clone() for p in params]
    opt=torch.optim.Adam(params,lr=4e-5,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=256.)
    rng=np.random.RandomState(1939)
    steps=360
    for i in range(steps):
        clean_share=.89 if clean_anchor else .30
        x,y,co,real,clean,tx,_=get_batch(entries,targets,table,rng,48,12,clean_share,True)
        buf[0]=co
        opt.param_groups[0]['lr']=4e-5*(.15+.85*(1+np.cos(np.pi*i/steps))/2)
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.float16):
            pred=net(x.contiguous(memory_format=torch.channels_last)).float()
            loss=output_loss(pred,y,sum(real),clean,5)
            reg=clean_regret(pred,y,teacher,x,clean,tx,real)
            loss=loss+(2.7 if clean_anchor else .55)*reg
            scaler.scale(loss).backward()
        scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(params,1.)
        scaler.step(opt);scaler.update()
    end=[p.detach().clone() for p in params]
    def score(full,tile):
        return .74*full[0]+.26*tile[0]-13*max(0.,-full[1]-.64)-5*max(0.,-tile[1]-.73)
    def rank(full,tile):
        return (bool(full[1]>=-.77 and tile[1]>=-.82),score(full,tile))
    prior_full=np.array(state['full_gains'])
    prior_tile=np.array(state['gains'])
    best=(rank(prior_full,prior_tile),-1.,prior_full,prior_tile)
    if rank(start_full,start_tile)>best[0]:best=(rank(start_full,start_tile),0.,start_full,start_tile)
    for alpha in [.25,.50,.75,1.]:
        for p,u,v in zip(params,start,end):p.copy_(u.lerp(v,alpha))
        full=check(True);tile=check(False)
        metric=rank(full,tile)
        print('tradeoff interpolation',alpha,np.round(full,3),np.round(tile,3),flush=True)
        if metric>best[0]:best=(metric,alpha,full,tile)
    handle.remove()
    if best[1]>=0:
        for p,u,v in zip(params,start,end):p.copy_(u.lerp(v,best[1]))
        R.save(net,OUTPUT)
        state['selection']=[version,'polish']
        state['full_gains']=best[2].tolist()
        state['gains']=best[3].tolist()
    state['polish']={'clean_anchor':bool(clean_anchor),'alpha':best[1],'before':start_full.tolist(),'full':best[2].tolist(),'tile':best[3].tolist()}
    print('selected tradeoff',state['polish'],flush=True)



def calibrate_output(state):
    """Fit a common additive RGB correction using the last convolution's own features."""
    rng=np.random.RandomState(7091)
    net=R.load()
    net.load_state_dict(torch.load(OUTPUT,map_location='cpu',weights_only=True))
    original=R.load()
    wide=state['selection'][0]>=3
    pos=state['lanes'][:4]
    detector=None
    if state['selection'][0]>=2:
        pos=pos+[state['domain_lane']]
        detector=Evidence().cuda()
        detector.load_state_dict(torch.load('work/detector3.pt' if wide else 'work/detector.pt',map_location=DEVICE,weights_only=True))
    if wide:pos=pos+[state['lanes'][6]]
    bound=None
    if state['selection'][0]>=4:
        pos=pos+[state['lanes'][7]]
        bound=Ceiling().cuda()
        bound.load_state_dict(torch.load('work/ceiling.pt',map_location=DEVICE,weights_only=True))
    posterior=None
    if state['selection'][0]>=5:
        pos=pos+[state['lanes'][4]]
        posterior=Posterior().cuda()
        posterior.load_state_dict(torch.load('work/posterior.pt',map_location=DEVICE,weights_only=True))
    tab=torch.arange(1,4097,device=DEVICE).clamp(max=12*DEPTH).float()*UNIT if wide else lookup()
    feed=[None]
    features=[None]
    def inject(module,args,out):
        z=out.clone();z[:,pos]=feed[0];return z
    def capture(module,args):
        features[0]=args[0][0]
    hooks=[blocks(net)[DEPTH-1].register_forward_hook(inject),
           net.model[10].register_forward_pre_hook(capture)]
    luma=torch.tensor([.299,.587,.114],device=DEVICE)[:,None,None]
    means=[None,None,None]
    counts=[0,0,0]
    valid=[]
    def collect(hr,lr,domain,validation):
        x=lr.float()/255
        h,w=x.shape[-2:]
        dc=None if detector is None else cues(net.model[0],detector,x[None],wide,bound,posterior)[0]
        p=min(64,h,w)
        locations=[(int(rng.randint(h-p+1)),int(rng.randint(w-p+1))) for _ in range(3)]
        locations.extend([(0,0),(h-p,w-p)])
        mat=None
        nrows=0
        ref_error=0
        for y,xx in locations:
            co=position(tab,h,w,y,xx,p)
            if dc is not None:co=torch.cat([co,dc[:,y:y+p,xx:xx+p]])
            feed[0]=co[None]
            patch=x[None,:,y:y+p,xx:xx+p]
            sr=net(patch)[0]
            a=features[0]
            mask=((sr>0)&(sr<1)).float()
            deriv=(mask*luma).sum(0)
            if domain!=2:
                gt=hr[:,4*y:4*(y+p),4*xx:4*(xx+p)].float()/255
                target=((gt-sr.clamp(0,1))*luma).sum(0)
                iy=torch.tensor(rng.randint(20,4*p-20,size=2048),device=DEVICE)
                ix=torch.tensor(rng.randint(20,4*p-20,size=2048),device=DEVICE)
                design=torch.stack([a[:,iy+dy,ix+dx] for dy in (-1,0,1) for dx in (-1,0,1)],1).reshape(-1,len(iy)).T
                slope=deriv[iy,ix,None]
                z=torch.cat([design*slope,slope,target[iy,ix,None]],1)
                if validation:
                    ref=original(patch)[0].clamp(0,1)
                    ref_error+=float((((gt-ref)*luma).sum(0)[iy,ix]).square().sum())
            else:
                # Pool both regressors and response over aligned 16-HR-pixel squares.
                target=F.avg_pool2d(hr[None,:,y:y+p,xx:xx+p],4,4)[0]
                obs=F.avg_pool2d(sr.clamp(0,1)[None],16,16)[0]
                target=((target-obs)*luma).sum(0)[1:-1,1:-1].reshape(-1,1)
                patches=[]
                for dy in (-1,0,1):
                    for dx in (-1,0,1):
                        v=a[:,16+dy:4*p-16+dy,16+dx:4*p-16+dx]*deriv[16:-16,16:-16]
                        patches.append(F.avg_pool2d(v[None],16,16)[0])
                design=torch.stack(patches,1).reshape(576,-1).T
                slope=F.avg_pool2d(deriv[None,None,16:-16,16:-16],16,16).reshape(-1,1)
                z=torch.cat([design,slope,target],1)
            gram_matrix=(z.T@z).double()
            mat=gram_matrix if mat is None else mat+gram_matrix
            nrows+=len(z)
        mat/=nrows
        if validation:
            valid.append((domain,mat,ref_error/nrows))
        else:
            # Approximate the per-image log-MSE objective and bound leverage in very smooth areas.
            wt=(mat[-1,-1].clamp_min(2e-5)+7e-5)**(-.70)
            term=mat*wt
            means[domain]=term if means[domain] is None else means[domain]+term
            counts[domain]+=1
    hs=R.fit_hr()
    for i,(hr,s,b,*_) in enumerate(views(hs[:38],6)):
        collect(hr,s,0,False)
        collect(hr,b,1,False)
        if (i+1)%38==0:print('readout training views',i+1,flush=True)
    for a in R.targets():
        s=byte_tensor(a);corrected=(s.float()/255/gain_map(*s.shape[-2:])).clamp(0,1)
        collect(corrected,s,2,False)
    for i,h0 in enumerate(hs[38:]):
        hr=h0[:h0.shape[0]//8*8,:h0.shape[1]//8*8]
        for view in range(2):
            if view:
                y=64;x=96
                h=min(8*(43+4*i),hr.shape[0]-y)
                w=min(8*(56+5*i),hr.shape[1]-x)
                hr=hr[y:y+h,x:x+w]
            gt=byte_tensor(hr)
            collect(gt,byte_tensor(degrade(hr)),0,True)
            collect(gt,byte_tensor(R.bicubic(hr)),1,True)
    base=[m/n for m,n in zip(means,counts)]
    def assessment(sol):
        vec=torch.cat([sol.flatten(),sol.new_tensor([-1.])])
        scores=[[],[]]
        for d,m,referr in valid:
            mse=(vec@(m@vec)).item()
            scores[d].append(10*np.log10(max(referr,1e-14)/max(mse,1e-14)))
        return [float(np.mean(v)) for v in scores]
    zero=base[0].new_zeros((577,1))
    before=assessment(zero)
    options=[]
    def objective(a):
        return a[0]-8*max(0.,-a[1]-.55)
    options.append((objective(before),zero,before,(0,0,0,0)))
    for clean_weight in [.45,1.1,2.8,6.0]:
        for real_weight in [.035,.12]:
            m=base[0]+clean_weight*base[1]+real_weight*base[2]
            for ridge in [.0003,.004,.035]:
                sol=R._solve(m[:-1,:-1],m[:-1,-1:],ridge)
                for scale in [.5,1.]:
                    delta=sol*scale
                    scores=assessment(delta)
                    options.append((objective(scores),delta,scores,(clean_weight,real_weight,ridge,scale)))
    options.sort(key=lambda item:item[0],reverse=True)
    for h in hooks:h.remove()
    features[0]=None;feed[0]=None
    last=net.model[10]
    w0=last.weight.detach().clone()
    b0=last.bias.detach().clone()
    def native_means():
        rows=[]
        for h0 in hs[38:]:
            hr=np.ascontiguousarray(h0[:h0.shape[0]//8*8,:h0.shape[1]//8*8])
            gt=R.to_t(hr)
            rows.append([R.psnr_y(net(R.to_t(lr)[None])[0],gt) for lr in (degrade(hr),R.bicubic(hr))])
        return (np.array(rows)-np.array(state['whole_base'])).mean(0).tolist()
    def combined(full,tiles):
        return .75*full[0]+.25*tiles[0]-12*max(0.,-full[1]-.63)-3*max(0.,-tiles[1]-.75)
    original_means=native_means()
    winner=(combined(original_means,before),zero,original_means,before,(0,0,0,0))
    candidates=[options[0],max(options,key=lambda o:o[2][0]-16*max(0.,-o[2][1]-.35))]
    seen=set()
    for _,delta,proxy,settings in candidates:
        if settings in seen or settings==(0,0,0,0):continue
        seen.add(settings)
        last.weight.copy_(w0);last.bias.copy_(b0)
        R._add(last,delta.repeat(1,3))
        full=native_means()
        score=combined(full,proxy)
        print('readout candidate full/tiles',np.round(full,3),np.round(proxy,3),settings,flush=True)
        feasible=full[1]>=-.79 or (original_means[1]<-.79 and full[1]>original_means[1])
        if feasible and score>winner[0]+.015:winner=(score,delta,full,proxy,settings)
    last.weight.copy_(w0);last.bias.copy_(b0)
    if winner[4]!=(0,0,0,0):
        torch.save({'weight':w0.cpu(),'bias':b0.cpu()},'work/readout_before.pt')
        R._add(last,winner[1].repeat(1,3))
        R.save(net,OUTPUT)
    print('readout native full before/after',original_means,winner[2],'chosen',winner[4],flush=True)
    state['readout']={'before':original_means,'after':winner[2],'tile_before':before,'tile_after':winner[3],'params':winner[4]}

def main():
    t0=time.monotonic()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    state=json.load(open(PROGRESS)) if os.path.exists(PROGRESS) else {'stage':0,'best':-100.}
    stage=state['stage']
    schedules=[(800,1.3e-4,.44),(1500,9e-5,.51),(1900,9e-5,.50),(2100,8e-5,.55),(2000,5e-5,.55),(1800,6e-5,.55),(1350,6e-5,.38)]
    if stage>=len(schedules):
        if 'polish' not in state:
            polish_tradeoff(state)
            with open(PROGRESS,'w') as f:json.dump(state,f)
            return
        if 'readout' not in state:
            calibrate_output(state)
            with open(PROGRESS,'w') as f:json.dump(state,f)
        print('All stages complete.')
        return
    steps,rate,clean_share=schedules[stage]
    rng=np.random.RandomState(1111+stage)
    hs=R.fit_hr()
    net=R.load()
    val=hs[38:]; train=hs[:38]
    table=lookup()
    buf=[None]
    if stage>=3:
        table=torch.arange(1,4097,device=DEVICE).clamp(max=12*DEPTH).float()*UNIT
    if stage==0:
        base=validate(net,val,[],table,buf,legacy=True)
        state['base']=base.tolist()
        lanes,inner=prepare(net,train)
        state.update(lanes=lanes,inner=inner)
    else:
        base=np.array(state['base'])
        lanes,inner=state['lanes'],state['inner']
        net.load_state_dict(torch.load(CHECKPOINT,map_location=DEVICE,weights_only=True))
    detector=None
    inject_lanes=lanes[:4].copy()
    if stage>=2:
        if stage==2:
            m,aux=prune_domain(net,lanes,inner)
            state.update(domain_lane=m,domain_aux=aux)
        else:
            m,aux=state['domain_lane'],state['domain_aux']
        inject_lanes.append(m)
    if stage>=3:
        if stage==3:
            extra=prune_wide(net,inner,aux)
            state['wide_aux']=extra
        else:extra=state['wide_aux']
        inject_lanes.append(lanes[6])
    bound=None
    if stage>=4:
        if stage==4:
            slots=prune_support(net,inner,aux)
            state['support_slots']=slots
            bound=fit_ceiling()
            torch.save(bound.state_dict(),'work/ceiling.pt')
        else:
            slots=state['support_slots']
            bound=Ceiling().cuda()
            bound.load_state_dict(torch.load('work/ceiling.pt',map_location=DEVICE,weights_only=True))
        inject_lanes.append(lanes[7])
    posterior=None
    if stage>=5:
        ps=posterior_slots(net,inner,aux) if stage==5 else state['posterior_slots']
        state['posterior_slots']=ps
        inject_lanes.append(lanes[4])
    if stage in [2,3]:
        original=R.load()
        base=validate(original,val,[],table,buf,stage=stage)
        state['base']=base.tolist()
        if stage==3:
            state['whole_base']=validate(original,val,[],table,buf,stage=3,whole=True).tolist()
        state['best']=-100.
        del original
    def inject(module,args,out):
        if buf[0] is None:
            return out
        x=out.clone()
        x[:,inject_lanes]=buf[0].to(x.dtype)
        return x
    handle=blocks(net)[DEPTH-1].register_forward_hook(inject)
    entries=views(train,stage)
    if stage>=6:
        # Internal examples contribute the source scenes at a smaller spatial scale.
        for a in R.targets():
            x=R.to_t(a)
            proxy=R.to_img(x/gain_map(*x.shape[-2:]))
            proxy=np.ascontiguousarray(proxy[:proxy.shape[0]//8*8,:proxy.shape[1]//8*8])
            entries.append((byte_tensor(proxy),byte_tensor(degrade(proxy)),byte_tensor(R.bicubic(proxy))))
    targets=[]
    for a in R.targets():
        x=byte_tensor(a)
        targets.append((x,(x.float()/255/gain_map(*x.shape[-2:])).clamp(0,1)))
    if stage>=2:
        if stage in [2,3]:
            # The last five real scenes serve only to check domain generalization here.
            detector=train_evidence(net.model[0],entries,targets[:15],val,R.targets()[15:])
            torch.save(detector.state_dict(),'work/detector3.pt' if stage>=3 else 'work/detector.pt')
        else:
            detector=Evidence().cuda()
            detector.load_state_dict(torch.load('work/detector3.pt' if stage>=3 else 'work/detector.pt',map_location=DEVICE,weights_only=True))
        for par in detector.parameters():par.requires_grad_(False)
        if stage==5:
            posterior=fit_posterior(net.model[0],detector,bound,entries,targets)
            torch.save(posterior.state_dict(),'work/posterior.pt')
        elif stage>5:
            posterior=Posterior().cuda()
            posterior.load_state_dict(torch.load('work/posterior.pt',map_location=DEVICE,weights_only=True))
        def score(a):
            return cues(net.model[0],detector,a[None].float()/255,stage>=3,bound,posterior)[0].half()
        entries=[(h,s,b,score(s),score(b)) for h,s,b in entries]
        targets=[(s,corrected,score(s)) for s,corrected in targets]
    del hs,train
    print('stage',stage,'lanes',lanes,'data ready at',round(time.monotonic()-t0,1),flush=True)
    params=[p for n,p in net.named_parameters() if stage<2 or not n.startswith('model.0.')]
    if stage>=6:
        params=[p for block in blocks(net)[DEPTH:] for p in block.parameters()]
        for layer in [net.model[1].sub[23],net.model[3],net.model[6],net.model[8],net.model[10]]:
            params+=list(layer.parameters())
    for p in params:p.requires_grad_(True)
    # Keep reserved outputs zero in the crop surrogate, including the global head skip.
    fixed=[(net.model[0],lanes)]
    for i,block in enumerate(blocks(net)[:DEPTH]):
        for j,rdb in enumerate(rdbs(block)):
            for l in range(1,6):
                fixed.append((conv(rdb,l),lanes if l==5 else inner[i][j][l-1]))
    if stage>=2:
        fixed=[(layer,idx) for layer,idx in fixed if layer is not net.model[0]]
        for i,block in enumerate(blocks(net)[:DEPTH]):
            for j,rdb in enumerate(rdbs(block)):
                for l in range(1,6):
                    fixed.append((conv(rdb,l),[m] if l==5 else aux[i][j][l-1]))
    if stage>=3:
        for i,block in enumerate(blocks(net)[:DEPTH]):
            for j,rdb in enumerate(rdbs(block)):
                for l in range(1,5):
                    idx=extra[i][j][l-1]
                    if idx:fixed.append((conv(rdb,l),idx))
    if stage>=4:
        for i in [0,9]:
            r=rdbs(blocks(net)[i])[0]
            for l,idx in enumerate(slots[str(i)],1):fixed.append((conv(r,l),idx))
    if stage>=5:
        r=rdbs(blocks(net)[17])[0]
        for l,idx in enumerate(ps,1):fixed.append((conv(r,l),idx))
    for layer,idx in fixed:
        ix=torch.tensor(idx,device=DEVICE)
        for param in [layer.weight,layer.bias]:
            if param.requires_grad:param.register_hook(lambda grad,ix=ix: grad.index_fill_(0,ix,0))
    opt=torch.optim.Adam(params,lr=rate,fused=True)
    # BF16 tensor-core convolutions for training. Evaluation and exported storage are FP32.
    scaler=torch.amp.GradScaler('cuda',init_scale=256.)
    net.to(memory_format=torch.channels_last)
    teacher=R.load().to(memory_format=torch.channels_last) if stage>=4 else None
    for step in range(1,steps+1):
        p=40 if stage==0 else (56 if stage in [4,5] else 48)
        x,y,co,real,clean,teacher_x,gain=get_batch(entries,targets,table,rng,p,12,clean_share,stage>=5,stage>=6)
        buf[0]=co
        for g in opt.param_groups:
            g['lr']=rate*(.16+.84*(1+np.cos(np.pi*(step-1)/steps))/2)*min(1,step/30)
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.bfloat16 if stage==0 else torch.float16):
            pred=net(x.contiguous(memory_format=torch.channels_last)).float()
            loss=output_loss(pred,y,sum(real),clean,stage)
            if teacher is not None:
                loss+=clean_regret(pred,y,teacher,x,clean,teacher_x,real)*(.65 if stage>=6 else 1.)
            if stage>=6:
                confidence=((co[:,-1:]-GATE_THRESHOLD)/GATE_WIDTH).clamp(0,1)*GATE_STRENGTH
                source_label=pred.new_tensor([not c for c in clean])[:,None,None,None]
                # A gate alone gave excessive clean drift on held-out images. Keep clean
                # labels exact, and temper the auxiliary source target only where ambiguous.
                fraction=source_label*(.52+.48*confidence)
                fraction[:sum(real)]=1
                desired=(x*(1+fraction*(gain.reciprocal()-1))).clamp(0,1)
                low=F.avg_pool2d(pred.clamp(0,1),16,8)
                wanted=F.avg_pool2d(desired,4,2)
                loss=loss*.72+2.6*(low[:,:,1:-1,1:-1]-wanted[:,:,1:-1,1:-1]).abs().mean()
        if stage:
            with torch.enable_grad():
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
        else:
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        if stage:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        if step%200==0:
            print('step',step,'loss',round(loss.item(),5),'seconds',round(time.monotonic()-t0,1),flush=True)
        if step in [steps//2,steps]:
            opt.zero_grad(set_to_none=True)
            buf[0]=None
            scores=validate(net,val,lanes,table,buf,base,detector,legacy=stage<2,stage=stage,bound=bound,posterior=posterior)
            ds,db=(scores-base).mean(0)
            quality=ds-5*max(0.,-db-.63)
            if stage>=3:
                whole_scores=validate(net,val,lanes,table,buf,np.array(state['whole_base']),detector,stage=stage,whole=True,bound=bound,posterior=posterior)
                full=(whole_scores-np.array(state['whole_base'])).mean(0)
                print('full-frame selection check',full,flush=True)
                quality=.65*full[0]+.35*ds-10*max(0.,-full[1]-.58)-3*max(0.,-db-.72)
            if quality>state['best']:
                # Write a complete native network; the crop-only hook is never serialized.
                export=R.load()
                export.load_state_dict(net.state_dict())
                install(export,lanes,inner)
                if stage>=2:install_domain(export,m,aux,detector)
                if stage>=3:install_wide(export,lanes,inner,m,extra,stage>=5)
                if stage>=4:install_support(export,lanes,m,slots,bound,stage>=6)
                if stage>=5:install_posterior(export,lanes,m,ps,posterior)
                R.save(export,OUTPUT)
                del export
                print('saved native network',stage,step,'quality',quality,flush=True)
                state.update(best=float(quality),selection=[stage,step],gains=[float(ds),float(db)])
                if stage>=3:state['full_gains']=full.tolist()
    handle.remove()
    R.save(net,CHECKPOINT)
    state['stage']=stage+1
    with open(PROGRESS,'w') as f:json.dump(state,f)
    print('completed stage',stage,'seconds',round(time.monotonic()-t0,1),flush=True)

if __name__=='__main__':
    main()



























