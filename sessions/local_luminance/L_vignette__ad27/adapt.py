"""Adapt the original RRDB model using centred source synthesis and frame-aware crops."""
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import resolve as R
from degrade import degrade

LUMA = (.299,.587,.114)

def byte_tensor(im):
    return torch.from_numpy(np.ascontiguousarray(im)).cuda().permute(2,0,1)

def field(h,w):
    u=torch.arange(w,device='cuda')-(w-1)*.5
    v=torch.arange(h,device='cuda')-(h-1)*.5
    r=(u[None,:].square()+v[:,None].square())/(.25*(h*h+w*w))
    return 1.-.23*r**1.1

def make_data(original):
    images=R.fit_hr()
    rows=[]
    for i,im in enumerate(images):
        h,w=im.shape[:2]
        im=np.ascontiguousarray(im[:h//8*8,:w//8*8])
        rgb=byte_tensor(im)
        clean=byte_tensor(R.bicubic(im))
        source=byte_tensor(degrade(im))
        with torch.autocast("cuda",dtype=torch.float16):
            pred=original((clean[None].float()/255).contiguous(memory_format=torch.channels_last))[0].float().clamp(0,1)
        weights=pred.new_tensor(LUMA)[:,None,None]
        Y=(pred*weights).sum(0)
        truth=((rgb.float()/255)*weights).sum(0)
        sigma=float((Y[4:-4,4:-4]-truth[4:-4,4:-4]).square().mean().sqrt())
        teacher=(Y*4096).round().short()
        # For randomized field locations reuse unattenuated radiance at the same optical sampling.
        # Half-code roundoff from an existing source pair is kept only on relocated examples.
        optics=(source.float()/field(*source.shape[-2:])).half()
        rows.append((rgb,source,clean,teacher,optics,sigma))
    return rows


def sample_batch(rows,rng,p,batch,clean_share):
    inputs=[]
    labels=[]
    teachers=[]
    boxes=[]
    scales=[]
    clean_flags=[]
    for j in range(batch):
        hr,src,bic,teacher,optics,sigma=rows[rng.randint(len(rows))]
        h,w=src.shape[-2:]
        clean=rng.rand()<clean_share
        def origin(n):
            v=rng.rand()
            if v<.035:return 0
            if v>.965:return n-p
            return rng.randint(n-p+1)
        y,x=origin(h),origin(w)
        iy,ix=y,x
        relocate=(not clean) and rng.rand()<.6
        if relocate: iy,ix=rng.randint(h-p+1),rng.randint(w-p+1)
        if relocate:
            u=torch.arange(p,device="cuda")[None,:]+x-(w-1)*.5
            v=torch.arange(p,device="cuda")[:,None]+y-(h-1)*.5
            g=1.-.23*((u*u+v*v)/(.25*(h*h+w*w)))**1.1
            patch=(optics[:,iy:iy+p,ix:ix+p].float()*g).round().clamp(0,255).byte()
        else:
            patch=(bic if clean else src)[:,iy:iy+p,ix:ix+p]
        target=hr[:,4*iy:4*(iy+p),4*ix:4*(ix+p)]
        anchor=teacher[None,4*iy:4*(iy+p),4*ix:4*(ix+p)]
        tensors=[patch,target,anchor]
        if rng.rand()<.5:
            tensors=[t.flip(-1) for t in tensors]
            x=w-x-p
        if rng.rand()<.5:
            tensors=[t.flip(-2) for t in tensors]
            y=h-y-p
        if rng.rand()<.5:
            tensors=[t.transpose(-1,-2) for t in tensors]
            h,w,y,x=w,h,x,y
        inputs.append(tensors[0])
        labels.append(tensors[1])
        teachers.append(tensors[2])
        clean_flags.append(clean)
        boxes.append((h,w,y,x))
        scales.append(sigma)
    return (torch.stack(inputs).float().div_(255).contiguous(memory_format=torch.channels_last),
            torch.stack(labels).float().div_(255),torch.stack(teachers).float().div_(4096),
            torch.tensor(clean_flags,device="cuda"),torch.tensor(scales,device="cuda"),boxes)


def evaluate(net,rows):
    results=[]
    for hr,src,bic,*_ in rows:
        values=[]
        for lr in (src,bic):
            with torch.autocast("cuda",dtype=torch.float16):
                sr=net((lr[None].float()/255).contiguous(memory_format=torch.channels_last))[0].float()
            values.append(R.psnr_y(sr,hr.float()/255))
        results.append(values)
    return np.array(results)

def choose_channels(net):
    # Prefer trunk components with small amplitude and weak downstream coupling.
    energy = torch.zeros(64, device="cuda")
    handles = []
    def measure(mod, args, y):
        energy.add_(y.float().square().mean((0,2,3)))
    for block in net.model[1].sub[:23]:
        handles.append(block.register_forward_hook(measure))
    for i,im in enumerate(R.targets()[:8]):
        h,w=im.shape[:2]
        net(R.to_t(im[h//2-32:h//2+32,w//2-32:w//2+32])[None])
    for handle in handles:
        handle.remove()
    strength = torch.zeros_like(energy)
    for block in net.model[1].sub[:23]:
        for dense in (block.RDB1,block.RDB2,block.RDB3):
            for j in range(1,6):
                w = getattr(dense,"conv"+str(j))[0].weight
                strength += w[:,:64].square().mean((0,2,3))
    return (energy*strength).argsort()[:6].tolist()


class FrameDistances:
    """Four one-sided padding signals implemented in ordinary RRDB filters."""
    def __init__(self, net):
        slots = choose_channels(net)
        self.slots = slots
        self.lookup = []
        self.handles = []
        self.patch = None
        nsteps = [0]*4
        print("distance slots", slots, flush=True)
        for i,block in enumerate(net.model[1].sub[:23]):
            axes = [0,1] if i%2==1 else [2,3]
            temps = slots[4:]
            for r,dense in enumerate([block.RDB1,block.RDB2,block.RDB3]):
                previous = None
                replaced = []
                for j in range(1,6):
                    conv = getattr(dense,"conv"+str(j))[0]
                    if j!=5 and i==0:
                        continue
                    final = j==5
                    if final:
                        picks=slots
                    else:
                        # Keep the original dense features with larger outgoing weights.
                        next_conv=getattr(dense,"conv"+str(j+1))[0]
                        start=64+32*(j-1)
                        importance=next_conv.weight[:,start:start+32].square().mean((0,2,3))
                        picks=importance.argsort()[:2].tolist()
                    if i>0:
                        conv.weight[:,slots]=0
                        if replaced:
                            conv.weight[:,replaced]=0
                    conv.weight[picks]=0
                    conv.bias[picks]=0
                    if i==0:
                        if r==2:
                            for q in slots:
                                conv.weight[q,q,1,1]=-30.
                    else:
                        if final and r==2:
                            for q in slots:
                                conv.weight[q,q,1,1]=-5.
                        for lane,axis in enumerate(axes):
                            q,t = slots[axis],temps[lane]
                            if r==0 and j==1:
                                conv.bias[picks[lane]]=1.
                                conv.weight[picks[lane],q,1,1]=-1.
                                continue
                            src=(t if j==1 else previous[lane])
                            dest=(picks[lane] if not final else (q if r==2 else t))
                            dy,dx=[(0,-1),(0,1),(-1,0),(1,0)][axis]
                            scale=(1. if not final else (-25. if r==2 else 5.))
                            conv.weight[dest,src,1+dy,1+dx]=.88*scale
                            conv.weight[dest,src,1,1]=.12*scale
                            if final and r==1:
                                conv.weight[t,t,1,1]=-5.
                            if final and r==2:
                                conv.weight[q,q,1,1]=-30.
                                conv.bias[q]=25.
                    mask=conv.weight.new_ones(conv.weight.shape[0])
                    mask[picks]=0
                    conv.weight.register_hook(lambda g,m=mask:g*m[:,None,None,None])
                    conv.bias.register_hook(lambda g,m=mask:g*m)
                    if not final:
                        previous=[64+32*(j-1)+idx for idx in picks]
                        replaced.extend(previous)
            if i>0:
                for axis in axes: nsteps[axis]+=14
            table=np.zeros((4,1024),np.float32)
            for axis,n in enumerate(nsteps):
                pmf=np.array([1.])
                for _ in range(n): pmf=np.convolve(pmf,[.12,.88])
                table[axis,:n]=1.-pmf.cumsum()[:n]
            self.lookup.append(torch.from_numpy(table).cuda())
            self.handles.append(block.register_forward_hook(self.hook(i)))

    def hook(self,index):
        def substitute(block,inputs,out):
            if self.patch is None:
                return
            o=out.clone(memory_format=torch.preserve_format)
            d=self.patch
            lut=self.lookup[index]
            for axis,q in enumerate(self.slots[:4]):
                o[:,q]=lut[axis,d[axis]]
            o[:,self.slots[4:]]=0.
            return o
        return substitute

    def positions(self, boxes,p):
        coords=torch.as_tensor(boxes,device="cuda",dtype=torch.long)
        h,w,y,x=coords.unbind(1)
        dx=torch.arange(p,device="cuda")[None,None,:]
        dy=torch.arange(p,device="cuda")[None,:,None]
        self.patch=[x[:,None,None]+dx,(w-x-1)[:,None,None]-dx,
                    y[:,None,None]+dy,(h-y-1)[:,None,None]-dy]

def train_frame(steps=1100,phase=1,rate=1.6e-4,clean_share=.43):
    start=time.time()
    rng=np.random.RandomState(1561+phase)
    torch.manual_seed(1561+phase)
    original=R.load().to(memory_format=torch.channels_last)
    rows=make_data(original)
    reference=evaluate(original,rows[36:])
    net=original
    net.requires_grad_(True)
    geometry=FrameDistances(net)
    # Exercise the serialized filters without the crop substitutions.
    wave=[]
    handle=net.model[1].sub[22].register_forward_hook(lambda m,a,b:wave.append(b[:,geometry.slots[:4]].clone()) and None)
    side=196
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        net(torch.zeros(1,3,side,side,device="cuda"))
    handle.remove()
    geometry.positions([(side,side,0,0)],side)
    delta=max(float((wave[0][:,axis]-geometry.lookup[-1][axis,geometry.patch[axis]]).abs().max()) for axis in range(4))
    geometry.patch=None
    print("native distance-channel maximum error",delta,flush=True)
    assert delta<.02, "Unexpected RRDB padding signal"
    if phase>1:
        net.load_state_dict(torch.load("work/frame_last.pt",map_location="cpu",weights_only=True))
    optimizer=torch.optim.Adam(net.parameters(),lr=rate,fused=True)
    lum=torch.tensor(LUMA,device="cuda")[None,:,None,None]
    p,batch=36,12
    best=-100.
    tracker=Path("work/frame_score.txt")
    if tracker.exists() and phase>1:
        best=float(tracker.read_text())
    print("gpu",torch.cuda.get_device_name(),"GB",round(torch.cuda.get_device_properties(0).total_memory/1e9,1),flush=True)
    for step in range(1,steps+1):
        frac=(step-1)/steps
        optimizer.param_groups[0]["lr"]=rate*(.18+.82*(1+np.cos(np.pi*frac))*.5)
        x,y,teacher,clean,sigma,boxes=sample_batch(rows[:36],rng,p,batch,clean_share)
        geometry.positions(boxes,p)
        with torch.enable_grad(),torch.autocast("cuda",dtype=torch.float16):
            output=net(x).float()
            err=(output-y)[:,:,12:-12,12:-12]
            ey=(err*lum).sum(1)
            yhat=(output*lum).sum(1)[:,12:-12,12:-12]
            rms=(ey.square().mean((1,2))+1e-6).sqrt()
            color=err.abs().mean((1,2,3))
            lp=F.avg_pool2d(ey[:,None],16,16).abs().mean((1,2,3))
            dist=(yhat-teacher[:,0,12:-12,12:-12])
            anchor=(dist.square().mean((1,2))+4e-6).sqrt()
            weight=(.033/sigma.clamp(.008,.09))**.65
            loss=((.63*rms+.22*color+.15*lp+.42*clean*anchor)*weight).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward(torch.full_like(loss,16))
        for param in net.parameters():
            if param.grad is not None:param.grad.div_(16)
        torch.nn.utils.clip_grad_norm_(net.parameters(),.7)
        optimizer.step()
        if step%100==0:print("step",step,"loss",round(float(loss),5),"sec",round(time.time()-start),flush=True)
        if step in (120,steps//2,steps):
            geometry.patch=None
            s=evaluate(net,rows[36:])-reference
            print("check",step,"means",s.mean(0).round(3),"individual",s.round(2).tolist(),flush=True)
            R.save(net,"work/frame_last.pt")
            if s[:,1].mean()>-.76 and s[:,0].mean()>best:
                R.save(net,"submission/edited.pt")
                best=s[:,0].mean()
                tracker.write_text(str(best))
                print("saved candidate",best,flush=True)
    return best



def classifier_features(net,x):
    block=net.model[1].sub[0]
    u=block.RDB2(block.RDB1(net.model[0](x)))
    dense=block.RDB3
    cat=u
    for conv in (dense.conv1,dense.conv2,dense.conv3,dense.conv4):
        cat=torch.cat([cat,conv(cat)],1)
    return cat

def fit_gate(net,slots,steps=1600,verbose=True):
    rng=np.random.RandomState(8721)
    torch.manual_seed(8721)
    images=R.fit_hr()
    pairs=[]
    for im in images:
        im=np.ascontiguousarray(im[:im.shape[0]//8*8,:im.shape[1]//8*8])
        pairs.append([R.to_t(R.bicubic(im)),R.to_t(degrade(im))])
    reals=[R.to_t(im) for im in R.targets()]
    gate=nn.Conv2d(192,1,3,padding=1).cuda()
    gate.weight.data.zero_()
    gate.bias.data.zero_()
    dense=net.model[1].sub[0].RDB3
    learn=list(dense.conv1.parameters())+list(dense.conv2.parameters())+list(dense.conv3.parameters())+list(dense.conv4.parameters())
    net.requires_grad_(False)
    for param in learn: param.requires_grad_(True)
    optim=torch.optim.Adam([{'params':gate.parameters(),'lr':.0025},{'params':learn,'lr':.00032}],fused=True)
    p=48
    def stats():
        def logit(x):
            with torch.autocast('cuda',dtype=torch.float16):
                a=gate(classifier_features(net,x[None])).float()[0,0]
            return [float(a[4:-4,4:-4].mean()),float(a[4:-4,4:-4].clamp(-8,8).mean())]
        tr=np.array([logit(x) for x in reals])
        sims=np.array([[logit(a) for a in pair] for pair in pairs[36:]])
        print("gate real",tr[:,1].round(2).tolist(),"val clean",sims[:,0,1].round(2).tolist(),"val model",sims[:,1,1].round(2).tolist(),flush=True)
    for step in range(steps):
        xs=[]
        targets=[]
        for k in range(10):
            a,b=pairs[rng.randint(36)]
            h,w=a.shape[-2:]
            y,x=rng.randint(h-p+1),rng.randint(w-p+1)
            for im,label in [(a,0.),(b,1.)]:
                v=im[:,y:y+p,x:x+p]
                if rng.rand()<.5:v=v.flip(-1)
                if rng.rand()<.5:v=v.transpose(-2,-1)
                if rng.rand()<.5:v=v.flip(-2)
                xs.append(v)
                targets.append(label)
        for k in range(4):
            u=reals[rng.randint(14)]
            h,w=u.shape[-2:]
            y,x=rng.randint(h-p+1),rng.randint(w-p+1)
            v=u[:,y:y+p,x:x+p]
            xs.append(v.transpose(-1,-2) if rng.rand()<.5 else v)
            targets.append(1.)
        x=torch.stack(xs).contiguous(memory_format=torch.channels_last)
        if step%3==1:
            x=(x*float(rng.uniform(.78,1.06))).clamp(0,1).mul(255).round().div(255)
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.float16):
            feat=classifier_features(net,x)
            logit=gate(feat).float()[:,:,4:-4,4:-4]
            labels=torch.tensor(targets,device='cuda')
            logits=logit.mean((1,2,3))
            # The field supplies evidence over a neighborhood, regularize the pointwise response.
            loss=F.binary_cross_entropy_with_logits(logits,labels*.96+.02)+.003*logit.square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        for group,rate in zip(optim.param_groups,[.0025,.00032]):
            group['lr']=rate*(.18+.82*(1+np.cos(np.pi*step/steps))*.5)
    if verbose:stats()
    # One scalar stored in four existing output rows. Outer and inner skip gains multiply to .04.
    conv=dense.conv5[0]
    for q in slots[:4]:
        conv.weight[q].add_(gate.weight[0]*(25*.065))
        conv.bias[q].add_(gate.bias[0]*(25*.065))
    net.requires_grad_(True)
    net.model[0].requires_grad_(False)
    net.model[1].sub[0].requires_grad_(False)

class EvidenceDistances:
    def __init__(self,net,geometry):
        self.slots=geometry.slots
        self.patch=None
        for h in geometry.handles:
            h.remove()
        for index,block in enumerate(net.model[1].sub[:23]):
            block.register_forward_hook(self.hook(index))
        kernel=np.array([1.])
        for _ in range(14):kernel=np.convolve(kernel,[.12,.88])
        self.kernel=torch.tensor(kernel,device='cuda',dtype=torch.float32)

    def hook(self,i):
        def sub(mod,args,y):
            if self.patch is None:return
            o=y.clone(memory_format=torch.preserve_format)
            o[:,self.slots[:2]]=self.patch[(i+1)//2,:,:2]
            o[:,self.slots[2:4]]=self.patch[i//2,:,2:4]
            o[:,self.slots[4:]]=0.
            return o
        return sub

    def maps(self,net,x):
        with torch.autocast('cuda',dtype=torch.float16):
            pred=net.model[1].sub[0](net.model[0]((x[None].float()/255).contiguous(memory_format=torch.channels_last)))
        u=pred[0,self.slots[:4]].float()
        values=[u.half()]
        for _ in range(11):
            fields=[]
            for j,(pad,k) in enumerate([
                ((14,0,0,0),self.kernel.flip(0).view(1,1,1,-1)),
                ((0,14,0,0),self.kernel.view(1,1,1,-1)),
                ((0,0,14,0),self.kernel.flip(0).view(1,1,-1,1)),
                ((0,0,0,14),self.kernel.view(1,1,-1,1))]):
                inside=(1.-u[None,j:j+1]).clamp_min(0)
                fields.append(1.-F.conv2d(F.pad(inside,pad),k)[0,0])
            u=torch.stack(fields)
            values.append(u.half())
        return torch.stack(values)


def oriented_rows(rows,frames,net,seed):
    rng=np.random.RandomState(seed)
    cache=[]
    for row in rows:
        hr,src,bic,teacher,optics,sigma=row
        # Use a different full-frame orientation on each pass. The optical model is radial.
        xs=[hr,src,bic,teacher[None]]
        if rng.rand()<.5:xs=[z.flip(-1) for z in xs]
        if rng.rand()<.5:xs=[z.flip(-2) for z in xs]
        if rng.rand()<.5:xs=[z.transpose(-2,-1) for z in xs]
        h,d,b,a=xs
        cache.append((h,d,b,a,sigma,frames.maps(net,d),frames.maps(net,b)))
    return cache


def target_metrics(net,native=False):
    rows=[]
    w=torch.tensor(LUMA,device='cuda')[:,None,None]
    for img in R.targets():
        x=R.to_t(img)
        with torch.autocast('cuda',dtype=torch.float16,enabled=not native):
            sr=net(x[None].contiguous(memory_format=torch.channels_last))[0].float().clamp(0,1)
        syn=R.to_t(degrade(R.to_img(sr)))
        e=((syn-x)*w).sum(0)*255
        ep=F.avg_pool2d(e[None,None],12,12)[0,0]
        f=field(*x.shape[-2:])
        pix=F.avg_pool2d((sr*w).sum(0)[None,None],4,4)[0,0]
        expected=(x*w).sum(0)/f
        sel=f<.91
        rows.append([float(ep.square().mean().sqrt()),float((pix[sel]-expected[sel]).mean()*255),
                     float((pix[~sel]-expected[~sel]).mean()*255),float(e.square().mean().sqrt())])
    return np.array(rows)




def install_brightness(net,slots):
    # Carry a light-level measurement alongside the texture cue in the four padding paths.
    gram=torch.zeros(193,193,device='cuda',dtype=torch.float64)
    rhs=torch.zeros(193,1,device='cuda',dtype=torch.float64)
    imgs=[R.bicubic(im) for im in R.fit_hr(36)]+R.targets()[:14]
    for j,im in enumerate(imgs):
        x=R.to_t(im)
        h,w=x.shape[-2:]
        for u,v in [(.24,.31),(.70,.69)]:
            y=int((h-64)*u)
            i=int((w-64)*v)
            p=x[None,:,y:y+64,i:i+64]
            z=classifier_features(net,p)[0,:,3:-3,3:-3].flatten(1).T
            z=torch.cat([z,torch.ones(len(z),1,device='cuda')],1).double()
            p=p[0,:,3:-3,3:-3]
            luma=(p*p.new_tensor(LUMA)[:,None,None]).sum(0)
            mx=p.amax(0)
            val=.6*luma+.4*mx-.48
            gram+=z.T@z
            rhs+=z.T@val.flatten().double()[:,None]
    reg=torch.diag(gram.diag().clamp_min(5.)*8e-6)
    coef=torch.linalg.solve(gram+reg,rhs)[:,0].float()
    conv=net.model[1].sub[0].RDB3.conv5[0]
    for q,sign in zip(slots[:4],[1.,-1.,1.,-1.]):
        conv.weight[q,:,1,1].add_(coef[:-1],alpha=25*.48*sign)
        conv.bias[q].add_(coef[-1],alpha=25*.48*sign)

def varied_rows(rows,frames,net,seed,teacher_net,add_smooth=False):
    rng=np.random.RandomState(seed)
    cache=[]
    for ii,row in enumerate(rows):
        hr,src,bic,teacher,optics,sigma=row
        smooth=add_smooth and (ii+seed)%6==0
        if smooth or rng.rand()<.42:
            # Re-expose the same allowed photograph, then re-render both domains.
            exponent=float(rng.uniform(.87,1.14))
            gain=float(rng.uniform(.83,1.14))
            value=(hr.float()/255).pow(exponent)*gain
            if smooth:
                # Low-detail ordinary inputs are particularly sensitive to small DC errors.
                # Draw their colour and spatial variation from this same photograph.
                h0,w0=value.shape[-2:]
                if rng.rand()<.45:
                    y0=rng.randint(0,h0-48)
                    x0=rng.randint(0,w0-48)
                    rgb=value[:,y0:y0+48,x0:x0+48].mean((1,2),keepdim=True)
                    value=rgb+.04*(value-rgb)
                n=rng.randint(3,36)
                grid=F.interpolate(value[None],size=(max(2,n*h0//w0),n),mode='area')
                value=F.interpolate(grid,size=(h0,w0),mode='bicubic',align_corners=False)[0]
            if rng.rand()<.12:
                value=(value*value.new_tensor(LUMA)[:,None,None]).sum(0,keepdim=True).expand_as(value)
            hr=(value.clamp(0,1)*255).round().byte()
            im=hr.permute(1,2,0).contiguous().cpu().numpy()
            src=byte_tensor(degrade(im))
            bic=byte_tensor(R.bicubic(im))
            optics=(src.float()/field(*src.shape[-2:])).half()
            with torch.autocast("cuda",dtype=torch.float16):
                pred=teacher_net((bic[None].float()/255).contiguous(memory_format=torch.channels_last))[0].float().clamp(0,1)
            lum=pred.new_tensor(LUMA)[:,None,None]
            yp=(pred*lum).sum(0)
            sigma=float((yp-(hr.float()/255*lum).sum(0)).square().mean().sqrt())
            teacher=(yp*4096).round().short()
        arrays=[hr,src,bic,teacher[None],optics]
        if rng.rand()<.65:
            # Shift in a symmetric extension. Recompute the field in the new frame.
            for dim in [-1,-2]:
                n=bic.shape[dim]
                shift=rng.randint(-n//2,n//2+1)
                for j in range(len(arrays)):
                    t=arrays[j]
                    nn=t.shape[dim]
                    idx=(torch.arange(nn,device='cuda')+shift*(nn//n))%(2*nn)
                    arrays[j]=t.index_select(dim,torch.minimum(idx,2*nn-1-idx))
            arrays[1]=(arrays[4].float()*field(*arrays[4].shape[-2:])).round().clamp(0,255).byte()
        if rng.rand()<.5:arrays=[t.flip(-1) for t in arrays]
        if rng.rand()<.5:arrays=[t.flip(-2) for t in arrays]
        if rng.rand()<.5:arrays=[t.transpose(-1,-2) for t in arrays]
        h,d,b,a,_=arrays
        cache.append((h,d,b,a,sigma,frames.maps(net,d),frames.maps(net,b)))
    return cache

def protect_rows(conv,indices):
    if not conv.weight.requires_grad:
        return
    mask=conv.weight.new_ones(conv.weight.shape[0])
    mask[indices]=0
    conv.weight.register_hook(lambda g,m=mask:g*m[:,None,None,None])
    conv.bias.register_hook(lambda g,m=mask:g*m)

def inexpensive_rows(dense,j,count):
    conv=getattr(dense,"conv"+str(j))[0]
    start=64+(j-1)*32
    importance=torch.zeros(32,device='cuda')
    for k in range(j+1,6):
        out=getattr(dense,"conv"+str(k))[0]
        importance+=out.weight[:,start:start+32].square().mean((0,2,3))
    protected=(conv.weight!=0).sum((1,2,3))<8
    return importance.masked_fill(protected,torch.inf).argsort()[:count].tolist()

def install_certificate(net,slots,rows):
    """Seed a clean-input cue from unusually bright peripheral pixels, then carry it inward."""
    # Pick a further low-energy component, disjoint from the six frame components.
    block=net.model[1].sub[3]
    dense=block.RDB3
    cost=dense.conv1[0].weight[:,:64].square().mean((0,2,3))
    cost[slots]=torch.inf
    q=int(cost.argmin())
    for rdb in (block.RDB1,block.RDB2):
        rdb.conv5[0].weight[q]=0.
        rdb.conv5[0].bias[q]=0.
    real=[byte_tensor(im) for im in R.targets()]
    def local_input(x):
        # Cache calibration features from complete frames, including real zero padding.
        with torch.autocast("cuda",dtype=torch.float16):
            z=net.model[0]((x[None].float()/255).contiguous(memory_format=torch.channels_last))
            for b in net.model[1].sub[:3]:z=b(z)
            z=block.RDB2(block.RDB1(z))
        return z.float()
    G=torch.zeros(577,577,device='cuda',dtype=torch.float64)
    B=torch.zeros(577,3,device='cuda',dtype=torch.float64)
    for n,x in enumerate([r[2] for r in rows[:36]]+real[:14]):
        z=local_input(x)
        # Random pixels plus a strip at each physical image edge.
        f=F.unfold(z,3,padding=1)[0].T
        h,w=x.shape[-2:]
        ids=torch.arange(h*w,device='cuda')
        edge=((ids%w<15)|(ids%w>=w-15)|(ids//w<15)|(ids//w>=h-15))
        ids=torch.cat([ids[n%37::37],ids[edge][n%7::7]])
        a=f[ids].double()
        a=torch.cat([a,torch.ones(len(a),1,device='cuda',dtype=a.dtype)],1)
        v=x.flatten(1).T[ids].double()/255
        G+=a.T@a
        B+=a.T@v
    coef=torch.linalg.solve(G+torch.diag(2e-6*G.diag().clamp_min(1.)),B).float()
    rgb_kernel=coef[:-1].T.reshape(3,64,3,3)
    def score(x):
        z=local_input(x)
        rgb=F.conv2d(z,rgb_kernel,coef[-1],padding=1)
        border=(z[:,slots[:4]]-.7).clamp_min(0).sum(1)
        return rgb.amax(1)[0]+.30*border[0]-.09
    # A small margin also covers errors in decoding RGB and reduced-precision convolution.
    max_real=max(float(score(x).max()) for x in real[:14])
    max_model=max(float(score(r[1]).max()) for r in rows[:36])
    threshold=max(.967,max_real+.008,max_model+.008)
    print("peripheral certificate cutoff",threshold,"training maxima",max_real,max_model,"slot",q,flush=True)
    print("certificate scores heldout source",[round(float(score(x).max()),3) for x in real[14:]],
          "heldout clean",[round(float(score(r[2]).max()),3) for r in rows[36:]],flush=True)

    # Construct ReLU and clipping from the native leaky-ReLU (slope .2).
    a,b,c,d=[inexpensive_rows(dense,j,k) for j,k in enumerate([7,3,1,2],1)]
    changed=[]
    for j,pick in enumerate([a,b,c,d,[q]],1):
        cv=getattr(dense,"conv"+str(j))[0]
        if changed:cv.weight[:,changed]=0
        cv.weight[pick]=0
        cv.bias[pick]=0
        if j<5:changed.extend([64+(j-1)*32+i for i in pick])
    cv=dense.conv1[0]
    cv.weight[a[:3]]=rgb_kernel
    cv.bias[a[:3]]=coef[-1]
    for dst,src in zip(a[3:],slots[:4]):
        cv.weight[dst,src,1,1]=1.
        cv.bias[dst]=-.7
    # t = RGB - cutoff + .30*(sum(ReLU(w-.70))-.30).
    cv=dense.conv2[0]
    for idx,row in enumerate(b):
        cv.weight[row,64+a[idx],1,1]=1.
        cv.weight[row,[64+i for i in a[3:]],1,1]=.375
        cv.weight[row,slots[:4],1,1]=-.075
        cv.bias[row]=.12-threshold
    cv=dense.conv3[0]
    # 100 times the sum over RGB of ReLU(t).
    cv.weight[c[0],[96+i for i in b],1,1]=125.
    cv.weight[c[0],[64+i for i in a[:3]],1,1]=-25.
    cv.weight[c[0],[64+i for i in a[3:]],1,1]=-28.125
    cv.weight[c[0],slots[:4],1,1]=5.625
    cv.bias[c[0]]=75.*(threshold-.12)-.45
    cv=dense.conv4[0]
    cv.weight[d,128+c[0],1,1]=1.
    cv.bias[d[1]]=-1.
    cv=dense.conv5[0]
    scale=25./16
    cv.weight[q,160+d[0],1,1]=1.25*scale
    cv.weight[q,160+d[1],1,1]=-1.25*scale
    cv.weight[q,q,1,1]=-30.
    cv.bias[q]=-.25*scale

    for block in net.model[1].sub[4:23]:
        for ir,rdb in enumerate((block.RDB1,block.RDB2,block.RDB3)):
            changed=[]
            previous=[]
            for j in range(1,6):
                cv=getattr(rdb,"conv"+str(j))[0]
                pick=([q] if j==5 else inexpensive_rows(rdb,j,2))
                cv.weight[:,q]=0
                if changed:cv.weight[:,changed]=0
                cv.weight[pick]=0
                cv.bias[pick]=0
                if j==1:
                    cv.weight[pick,q]=32.
                    cv.bias[pick]=cv.bias.new_tensor([-.8,-1.8])
                elif j<5:
                    cv.weight[pick,previous[0]]=2.5
                    cv.weight[pick,previous[1]]=-2.5
                    cv.bias[pick]=cv.bias.new_tensor([-5.3,-6.3])
                else:
                    gain=(25. if ir==2 else 5.)/16
                    cv.weight[q,previous[0],1,1]=1.25*gain
                    cv.weight[q,previous[1],1,1]=-1.25*gain
                    cv.weight[q,q,1,1]=-5.
                    cv.bias[q]=-.25*gain
                protect_rows(cv,pick)
                previous=[64+(j-1)*32+k for k in pick]
                changed.extend(previous)
    net.model[0].requires_grad_(False)
    for block in net.model[1].sub[:4]:block.requires_grad_(False)
    return q


class FullFrameCache:
    """Cache exact native nonlocal channels to train on small spatial crops."""
    def __init__(self,net,geo,q):
        for h in geo.handles:h.remove()
        self.patch=None
        self.capture=None
        self.q=q
        self.slots=geo.slots
        for i,b in enumerate(net.model[1].sub[:23]):b.register_forward_hook(self.hook(i))

    def hook(self,i):
        def record(mod,args,y):
            ids=self.slots[:4]+[self.q]
            if self.capture is not None:
                self.capture.append(y[0,ids].half())
            if self.patch is None:return
            o=y.clone(memory_format=torch.preserve_format)
            n=4 if i<3 else 5
            o[:,ids[:n]]=self.patch[i,:,:n]
            o[:,self.slots[4:]]=0.
            return o
        return record

    def maps(self,net,x):
        self.capture=[]
        with torch.autocast("cuda",dtype=torch.float16):
            z=net.model[0]((x[None].float()/255).contiguous(memory_format=torch.channels_last))
            for b in net.model[1].sub[:23]:z=b(z)
        data=torch.stack(self.capture)
        self.capture=None
        return data

def train_stage(phase, steps, rate, clean_share, real_share):
    torch.manual_seed(4320+phase)
    rng=np.random.RandomState(4320+phase)
    start=time.time()
    net=R.load().to(memory_format=torch.channels_last)
    rows=make_data(net)
    reference=evaluate(net,rows[36:])
    target0=target_metrics(net)
    net.requires_grad_(True)
    geo=FrameDistances(net)
    if phase==1:
        net.load_state_dict(torch.load("work/frame_last.pt",weights_only=True,map_location="cpu"))
        fit_gate(net,geo.slots)
    elif phase==2:
        net.load_state_dict(torch.load("work/evidence_initial.pt",weights_only=True,map_location="cpu"))
        net.model[0].requires_grad_(False)
        net.model[1].sub[0].requires_grad_(False)
        install_brightness(net,geo.slots)
    if phase<=2:
        frames=EvidenceDistances(net,geo)
    else:
        net.load_state_dict(torch.load("work/precert.pt",weights_only=True,map_location="cpu"))
        q=install_certificate(net,geo.slots,rows)
        frames=FullFrameCache(net,geo,q)
        if phase>3:
            initial="work/bridge.pt" if phase==4 else "work/canonical_last.pt"
            net.load_state_dict(torch.load(initial,weights_only=True,map_location="cpu"))
    real=[]
    for im in R.targets()[:14]:
        x=byte_tensor(im)
        real.append((x,frames.maps(net,x),field(*x.shape[-2:])))
    optimizer=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=rate,fused=True)
    canonical_phase=phase>=4
    p,batch=(56,8) if canonical_phase else (40,12)
    border=32 if canonical_phase else 16
    lr_border=border//4
    lum=torch.tensor(LUMA,device='cuda')[None,:,None,None]
    bestpath=Path("work/frame_score.txt")
    best=float(bestpath.read_text()) if bestpath.exists() else -100.
    teacher_net=R.load().to(memory_format=torch.channels_last) if phase>=2 else None
    trained=[param for param in net.parameters() if param.requires_grad]
    ema=[param.detach().clone() for param in trained] if phase>=2 else None
    fixed=oriented_rows(rows[:36],frames,net,891+phase) if phase>=3 else None
    activation=[]
    def record_latent(mod,inputs,output):
        if torch.is_grad_enabled():
            activation.append(output)
    capture=net.model[1].register_forward_hook(record_latent) if canonical_phase else None
    interval=steps//(3 if phase==1 else 4)
    cache=None
    for step in range(1,steps+1):
        if (step-1)%interval==0:
            cache=None
            frames.patch=None
            if phase==1:
                cache=oriented_rows(rows[:36],frames,net,phase*910+step)
            elif phase==2:
                cache=varied_rows(rows[:36],frames,net,phase*910+step,teacher_net)
            else:
                cache=fixed+varied_rows(rows[:36],frames,net,phase*910+step,teacher_net,add_smooth=True)
        frac=(step-1)/steps
        optimizer.param_groups[0]["lr"]=rate*(.17+.83*(1+np.cos(np.pi*frac))*.5)
        xs=[]
        ys=[]
        anchors=[]
        fields=[]
        scales=[]
        ismodel=[]
        isclean=[]
        low=[]
        canonical_inputs=[]
        for j in range(batch):
            r=rng.rand()<real_share
            clean=(not r) and rng.rand()<clean_share
            if r:
                x,mapping,gain=real[rng.randint(len(real))]
                sigma=.035
            else:
                hr,src,bic,teacher,sigma,ds,bs=cache[rng.randint(len(cache))]
                x,mapping=(bic,bs) if clean else (src,ds)
            h,w=x.shape[-2:]
            def origin(n):
                v=rng.rand()
                return 0 if v<.024 else (n-p if v>.976 else rng.randint(n-p+1))
            iy,ix=origin(h),origin(w)
            cut=x[:,iy:iy+p,ix:ix+p]
            xs.append(cut)
            if canonical_phase:
                canonical_inputs.append(cut if r else bic[:,iy:iy+p,ix:ix+p])
            fields.append(mapping[:,:,iy:iy+p,ix:ix+p])
            if r:
                yy=torch.zeros(3,4*p,4*p,device='cuda',dtype=torch.uint8)
                anchor=torch.zeros(1,4*p,4*p,device='cuda',dtype=torch.int16)
                lo=cut.float()/255/gain[iy:iy+p,ix:ix+p]
            else:
                yy=hr[:,4*iy:4*(iy+p),4*ix:4*(ix+p)]
                anchor=teacher[:,4*iy:4*(iy+p),4*ix:4*(ix+p)]
                lo=torch.zeros(3,p,p,device='cuda')
            ys.append(yy)
            anchors.append(anchor)
            low.append(lo)
            scales.append(sigma)
            ismodel.append(not r)
            isclean.append(clean)
        frames.patch=torch.stack(fields,1)
        x=torch.stack(xs).float().div_(255).contiguous(memory_format=torch.channels_last)
        y=torch.stack(ys).float().div_(255)
        teacher=torch.stack(anchors).float().div_(4096)
        sigma=torch.tensor(scales,device='cuda')
        paired=torch.tensor(ismodel,device='cuda')
        clean=torch.tensor(isclean,device='cuda')
        if canonical_phase:
            canonical=torch.stack(canonical_inputs).float().div_(255).contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda',dtype=torch.float16):
                features=teacher_net.model[1](teacher_net.model[0](canonical)).float()[:,:,8:-8,8:-8]
            activation.clear()
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.float16):
            output=net(x).float()
            err=(output-y)[:,:,border:-border,border:-border]
            ey=(err*lum).sum(1)
            yhat=(output*lum).sum(1)[:,border:-border,border:-border]
            rms=(ey.square().mean((1,2))+1e-6).sqrt()
            color=err.abs().mean((1,2,3))
            lp=F.avg_pool2d(ey[:,None],16,16).abs().mean((1,2,3))
            dist=yhat-teacher[:,0,border:-border,border:-border]
            anchor=(dist.square().mean((1,2))+4e-6).sqrt()
            clean_penalty={1:.55,2:1.25}.get(phase,.85)
            weight=(.033/sigma.clamp(.007,.09))**.70 if phase==1 else (.033/sigma.clamp(.004,.09))**.93
            low_err=F.avg_pool2d(output,4,4)-torch.stack(low)
            low_err=F.avg_pool2d(low_err[:,:,lr_border:-lr_border,lr_border:-lr_border],8,8)
            real_loss=(low_err.square().mean((1,2,3))+4e-6).sqrt()
            loss=(paired*(.64*rms+.21*color+.15*lp+clean_penalty*clean*anchor)*weight+
                  (~paired)*.82*real_loss).mean()
            if canonical_phase:
                truth=(y*lum).sum(1)[:,32:-32,32:-32]
                patch_error=(teacher[:,0,32:-32,32:-32]-truth).square().mean((1,2)).sqrt()
                scale=(.55*sigma+.45*patch_error).clamp(.004,.09)
                ratio=dist.square().mean((1,2))/scale.square()
                risk=torch.where(ratio<4.,ratio,4.*ratio.clamp_min(4.).sqrt()-4.)
                latent=activation[0].float()[:,:,8:-8,8:-8]
                feature_error=(latent-features).abs().mean((2,3))
                feature_scale=features.abs().mean((2,3)).clamp_min(.08)
                consistency=(feature_error/feature_scale).mean(1)
                loss=loss+(.011 if phase==4 else .030)*(clean*risk).mean()+.029*(paired*consistency).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward(torch.full_like(loss,16))
        for par in net.parameters():
            if par.grad is not None:par.grad.div_(16)
        torch.nn.utils.clip_grad_norm_(net.parameters(),.7)
        optimizer.step()
        if ema is not None:
            torch._foreach_lerp_(ema,trained,1./min(100.,float(step)))
        if step%200==0: print("evidence",phase,step,round(float(loss),5),round(time.time()-start),flush=True)
        checks=((120,steps//3,2*steps//3,steps) if phase==1 else
                (160,steps//4,steps//2,3*steps//4,steps))
        if step in checks:
            frames.patch=None
            current=[param.data for param in trained]
            if ema is not None:
                for param,average in zip(trained,ema):param.data=average
            s=evaluate(net,rows[36:])-reference
            print("validation",phase,step,s.mean(0).round(3),s.round(2).tolist(),flush=True)
            checkpoint=("work/canonical_last.pt" if canonical_phase else
                        "work/cert_last.pt" if phase==3 else "work/evidence_last.pt")
            R.save(net,checkpoint)
            if s[:,1].mean()>-.76 and s[:,0].mean()>best:
                best=float(s[:,0].mean())
                bestpath.write_text(str(best))
                R.save(net,"submission/edited.pt")
                print("saved",best,flush=True)
            if step!=steps:
                for param,value in zip(trained,current):param.data=value
    if capture is not None:
        capture.remove()
    tm=target_metrics(net)
    print("target pooled RMSE, edge and center signed bias, pixel RMSE baseline -> candidate",
          target0.mean(0).round(3),tm.mean(0).round(3),"reserved",target0[14:].mean(0).round(3),tm[14:].mean(0).round(3),flush=True)

def inspect_pipeline():
    """Summarize field limits and profile the effective kernel on the unpaired images."""
    for name,images in (("source",R.targets()),("bicubic",[R.bicubic(h) for h in R.fit_hr(36)])):
        per_image=[]
        for im in images:
            peak=byte_tensor(im).amax(0).float()
            limit=255*field(*peak.shape)
            diff=peak-limit
            per_image.append([float(diff.max()),float((diff>2).float().mean())])
        a=np.array(per_image)
        print(name,"largest ceiling excess and mean fraction over two codes",
              round(float(a[:,0].max()),3),round(float(a[:,1].mean()),5),flush=True)
    R.compare(degrade,n=36)


def latent_bridge():
    """Match the original model's bicubic trunk representation on both types of pair."""
    model=R.load().to(memory_format=torch.channels_last)
    teacher=R.load().to(memory_format=torch.channels_last)
    rows=make_data(teacher)
    reference=evaluate(teacher,rows[36:])
    model.load_state_dict(torch.load("work/cert_last.pt",map_location="cpu",weights_only=True))
    # The high-resolution decoder paired with these latent targets is the original decoder.
    for idx in (3,6,8,10):
        model.model[idx].load_state_dict(teacher.model[idx].state_dict())
    trunk=model.model[1].sub
    conv=trunk[23]
    if not isinstance(conv,torch.nn.Conv2d):conv=conv[0]
    basew=conv.weight.clone()
    baseb=conv.bias.clone()
    normal=[R._new(64,64) for _ in range(2)]
    rng=np.random.RandomState(961)
    for row in rows[:36]:
        _,source,clean,_,_,sigma=row
        with torch.autocast("cuda",dtype=torch.float16):
            tc=teacher.model[1](teacher.model[0]((clean[None].float()/255).contiguous(memory_format=torch.channels_last))).float()[0]
        for dom,inp in enumerate((source,clean)):
            with torch.autocast("cuda",dtype=torch.float16):
                skip=model.model[0]((inp[None].float()/255).contiguous(memory_format=torch.channels_last))
                z=skip
                for block in trunk[:23]:z=block(z)
                current=(conv(z)+skip).float()[0]
            h,w=inp.shape[-2:]
            iy=torch.tensor(rng.randint(h,size=11000),device='cuda')
            ix=torch.tensor(rng.randint(w,size=11000),device='cuda')
            padded=F.pad(z[0],(1,1,1,1))
            design=torch.stack([padded[:,iy+a,ix+b] for a in range(3) for b in range(3)],1).permute(2,0,1).reshape(len(ix),-1).double()
            design=torch.cat([design,torch.ones_like(design[:,:1])],1)
            residual=(tc-current)[:,iy,ix].T.double()
            weight=(.03/max(.005,min(sigma,.09)))**1.35
            G,B=normal[dom]
            G.addmm_(design.T,design,alpha=weight)
            B.addmm_(design.T,residual,alpha=weight)
    bestpath=Path("work/frame_score.txt")
    best=float(bestpath.read_text()) if bestpath.exists() else -100
    top=-100
    for weight in (1.,4.,12.,35.):
        g=normal[0][0]+weight*normal[1][0]
        b=normal[0][1]+weight*normal[1][1]
        sol=R._solve(g,b,3e-5)
        conv.weight.copy_(basew)
        conv.bias.copy_(baseb)
        R._add(conv,sol)
        s=(evaluate(model,rows[36:])-reference)
        mean=s.mean(0)
        print("bridge clean weight",weight,mean.round(3),s.round(2).tolist(),flush=True)
        utility=mean[0]+1.65*min(0.,mean[1]+.55)
        if utility>top:
            top=utility;R.save(model,"work/bridge.pt")
        if mean[1]>-.74 and mean[0]>best:
            best=mean[0];bestpath.write_text(str(best));R.save(model,"submission/edited.pt")
            print("selected bridge",weight,flush=True)


def calibrate_highlight_seed(net,q,rows):
    """Average the decoded colour spatially and require three neighbouring witnesses."""
    block=net.model[1].sub[3]
    dense=block.RDB3
    cv2,cv3=dense.conv2[0],dense.conv3[0]
    locations=(cv3.weight[:,96:128,1,1]>110).nonzero()
    unique,counts=torch.unique(locations[:,0],return_counts=True)
    row=int(unique[counts==3][0])
    indicator=(cv3.weight[row,96:128,1,1]>110).nonzero().flatten().tolist()
    old=.12-float(cv2.bias[indicator[0]])
    k=cv2.weight.new_tensor([1,2,1])
    k=k[:,None]*k[None,:]/16.
    for idx in indicator:
        col=64+int((cv2.weight[idx,64:96,1,1]==1.).nonzero()[0,0])
        cv2.weight[idx,col]=k
        cv3.weight[row,col]=-25.*k
    def cluster_score(x):
        read=[]
        def capture(module,args,y):
            read.append(y[0,indicator].float().amax(0)+old)
        handle=cv2.register_forward_hook(capture)
        with torch.autocast("cuda",dtype=torch.float16):
            z=net.model[0]((x[None].float()/255).contiguous(memory_format=torch.channels_last))
            for b in net.model[1].sub[:4]:z=b(z)
        handle.remove()
        area=F.unfold(read[0][None,None],3,padding=1)[0]
        return float(area.kthvalue(7,dim=0).values.max())
    real=[byte_tensor(im) for im in R.targets()]
    real_peak=max(cluster_score(x) for x in real[:14])
    sim_peak=max(cluster_score(r[1]) for r in rows[:36])
    cutoff=max(.96,real_peak+.003,sim_peak+.003)
    shift=cutoff-old
    cv2.bias[indicator]-=shift
    cv3.bias[row]+=75*shift
    first=net.model[1].sub[4].RDB1.conv1[0]
    flags=(first.weight[:,q,0,0]==32.).nonzero().flatten()
    assert len(flags)==2
    first.bias[flags]-=3.5
    print("cluster cutoff",round(cutoff,5),"previous",round(old,5),"fit peaks",real_peak,sim_peak,flush=True)


def repair_certified_clean(start_path,steps=1100):
    """Fit only connections from the propagated clean-input cue to ordinary features."""
    torch.manual_seed(7091)
    rng=np.random.RandomState(7091)
    orig=R.load().to(memory_format=torch.channels_last)
    rows=make_data(orig)
    ref=evaluate(orig,rows[36:])
    net=R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(start_path,weights_only=True,map_location="cpu"))
    slots=choose_channels(orig)
    # The seed readout has two explicitly written coefficients of magnitude 1.953125.
    cv=net.model[1].sub[3].RDB3.conv5[0]
    candidates=((cv.weight[:,160:192,1,1].abs()-1.953125).abs()<1e-5).sum(1)
    q=int((candidates==2).nonzero()[0,0])
    calibrate_highlight_seed(net,q,rows)
    class Layout:
        handles=[]
    layout=Layout()
    layout.slots=slots
    frames=FullFrameCache(net,layout,q)
    orig_tm=target_metrics(net)
    net.requires_grad_(False)
    selected=[]
    for b in net.model[1].sub[4:23]:
        for dense in (b.RDB1,b.RDB2,b.RDB3):
            for j in range(1,6):
                conv=getattr(dense,"conv"+str(j))[0]
                normal=(conv.weight!=0).sum((1,2,3))>45
                mask=torch.zeros_like(conv.weight)
                mask[normal,q]=1.
                conv.weight.requires_grad_(True)
                conv.weight.register_hook(lambda grad,m=mask:grad*m)
                selected.append(conv.weight)
    tail=net.model[1].sub[23]
    if not isinstance(tail,nn.Conv2d):tail=tail[0]
    mask=torch.zeros_like(tail.weight)
    mask[:,q]=1.
    tail.weight.requires_grad_(True)
    tail.weight.register_hook(lambda g:g*mask)
    selected.append(tail.weight)
    opt=torch.optim.Adam(selected,lr=.0008,fused=True)
    ema=[p.detach().clone() for p in selected]
    fixed=oriented_rows(rows[:36],frames,net,2031)
    cache=None
    bestfile=Path("work/frame_score.txt")
    best=float(bestfile.read_text())
    p=48
    for step in range(1,steps+1):
        if step in (1,steps//2+1):
            cache=None
            frames.patch=None
            cache=fixed+varied_rows(rows[:36],frames,net,7211+step,orig,add_smooth=True)
            available=[]
            for record in cache:
                m=record[-1][-1,4]
                loc=(m[::8,::8]>.035).nonzero().cpu().numpy()*8
                if len(loc):available.append((record,loc))
        xs=[]
        targets=[]
        anchors=[]
        banks=[]
        sigmas=[]
        for _ in range(10):
            record,loc=available[rng.randint(len(available))]
            hr,_,x,teacher,sigma,_,maps=record
            h,w=x.shape[-2:]
            y0,x0=loc[rng.randint(len(loc))]
            y=int(np.clip(y0-rng.randint(p),0,h-p))
            i=int(np.clip(x0-rng.randint(p),0,w-p))
            xs.append(x[:,y:y+p,i:i+p])
            targets.append(hr[:,4*y:4*(y+p),4*i:4*(i+p)])
            anchors.append(teacher[:,4*y:4*(y+p),4*i:4*(i+p)])
            banks.append(maps[:,:,y:y+p,i:i+p])
            sigmas.append(sigma)
        x=torch.stack(xs).float().div_(255).contiguous(memory_format=torch.channels_last)
        target=torch.stack(targets).float().div_(255)
        anchor=torch.stack(anchors).float().div_(4096)[:,0,24:-24,24:-24]
        frames.patch=torch.stack(banks,1)
        sigma=torch.tensor(sigmas,device='cuda').clamp(.004,.09)
        lum=x.new_tensor(LUMA)[None,:,None,None]
        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.float16):
            sr=net(x).float()
            pred=(sr*lum).sum(1)[:,24:-24,24:-24]
            gt=(target*lum).sum(1)[:,24:-24,24:-24]
            anchor_rms=((pred-anchor).square().mean((1,2))+1e-6).sqrt()
            gt_rms=((pred-gt).square().mean((1,2))+1e-6).sqrt()
            loss=((.8*anchor_rms+.2*gt_rms)*(.033/sigma)**.90).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(selected,.8)
        opt.param_groups[0]['lr']=.00125*(.12+.88*(1+np.cos(np.pi*step/steps))/2)
        opt.step()
        torch._foreach_lerp_(ema,selected,1/min(60,step))
        if step in (200,steps//2,steps):
            frames.patch=None
            raw=[v.data for v in selected]
            for v,a in zip(selected,ema):v.data=a
            s=evaluate(net,rows[36:])-ref
            print("clean-only columns",step,s.mean(0).round(3),s.round(2).tolist(),flush=True)
            R.save(net,"work/repair.pt")
            if s[:,1].mean()>-.76 and s[:,0].mean()>best:
                best=s[:,0].mean()
                bestfile.write_text(str(best))
                R.save(net,"submission/edited.pt")
                print("selected clean-column edit",flush=True)
            if step!=steps:
                for v,a in zip(selected,raw):v.data=a
    print("real consistency before/after column fit",orig_tm.mean(0).round(3),target_metrics(net).mean(0).round(3),flush=True)

def audit():
    base=R.load().to(memory_format=torch.channels_last)
    edited=R.load().to(memory_format=torch.channels_last)
    state=torch.load("submission/edited.pt",map_location="cpu",weights_only=True)
    edited.load_state_dict(state,strict=True)
    assert all(torch.isfinite(value).all() for value in state.values())
    tiny=R.fit_hr(1)[0][:8,:24].copy()
    d=degrade(tiny)
    assert d.shape==(2,6,3) and d.dtype==np.uint8 and np.array_equal(d,degrade(tiny))
    print("state tensors",len(state),"trainable architecture parameters",sum(p.numel() for p in edited.parameters()))
    rows=[]
    stress=[]
    annuli=[]
    for im in R.fit_hr()[36:]:
        original=im
        im=np.ascontiguousarray(im[:im.shape[0]//8*8,:im.shape[1]//8*8])
        cand=[]
        for domain,(inp,ref) in enumerate([(degrade(im),im),(R.bicubic(original),original)]):
            vals=[]
            for model in [base,edited]:
                sr=model(R.to_t(inp)[None].contiguous(memory_format=torch.channels_last))[0]
                vals.append(R.psnr_y(sr,R.to_t(ref)))
                if domain==0:
                    # Mean signed error in three radial bands.
                    y=(sr.clamp(0,1)-R.to_t(im))*sr.new_tensor(LUMA)[:,None,None]
                    a=F.avg_pool2d(y.sum(0)[None,None],4,4)[0,0]*255
                    f=field(*inp.shape[:2])
                    annuli.append([float(a[f> .97].mean()),float(a[(f<=.97)&(f>.9)].mean()),float(a[f<=.9].mean())])
            cand.append(vals)
        rows.append(cand)
        # Check some uncropped-size ordinary inputs when the underlying photograph is softly focused.
        t=R.to_t(original)
        k=t.new_tensor([1,4,6,4,1])/16
        blur=F.conv2d(F.pad(t[None],(2,2,2,2),mode='reflect'),(k[:,None]*k[None,:])[None,None].expand(3,1,5,5),groups=3)[0]
        soft=R.to_img(blur)
        x=R.to_t(R.bicubic(soft))[None].contiguous(memory_format=torch.channels_last)
        stress.append([R.psnr_y(m(x)[0],R.to_t(soft)) for m in [base,edited]])
    a=np.array(rows)
    print('original and final absolute means',a.mean(0).round(4))
    d=a[:,:,1]-a[:,:,0]
    print('per image (source and ordinary delta)',d.round(3).tolist(), 'mean',d.mean(0).round(4))
    print('mean signed source error center/middle/rim',np.array(annuli).reshape(-1,2,3).mean(0).round(3))
    z=np.diff(stress,axis=1)
    print('soft ordinary mean delta',z.mean().round(4),'individual',z[:,0].round(3).tolist())
    for net in (base,edited):
        areas=[]
        handle=None
        detector=net.model[1].sub[3].RDB3.conv5[0]
        rows_with_seed=((detector.weight[:,160:192,1,1].abs()-1.953125).abs()<1e-5).sum(1)
        if int((rows_with_seed==2).sum())==1:
            channel=int((rows_with_seed==2).nonzero()[0,0])
            def measure(mod,args,x):
                areas.append(float((x[0,channel]>.04).float().mean()))
            handle=net.model[1].sub[22].register_forward_hook(measure)
        a=target_metrics(net,native=True)
        if handle is not None:
            handle.remove()
            print("actual target areas receiving the ordinary cue",np.array(areas).round(4).tolist())
        print('real LR reprojection pooled RMSE/rim bias/inner bias/raw RMSE',a.mean(0).round(4),'heldout6',a[14:].mean(0).round(4),flush=True)

def run_next_stage():
    """Run one phase per relay invocation and keep recovery files in work/."""

    work=Path("work")
    work.mkdir(exist_ok=True)
    Path("submission").mkdir(exist_ok=True)
    progress=work/"adapt-stage.txt"
    label=progress.read_text().strip() if progress.exists() else "0"
    print("recipe phase",label,flush=True)
    if label=="0":
        net=R.load()
        net.model[10].weight.mul_(1.005)
        net.model[10].bias.mul_(1.005)
        R.save(net,"submission/edited.pt")
        del net
        (work/"frame_score.txt").write_text("0.17596")
        inspect_pipeline()
        train_frame()
        next_label="1"
    elif label=="1":
        train_stage(1,1800,.00011,.43,.12)
        (work/"evidence_last.pt").replace(work/"evidence_initial.pt")
        next_label="2"
    elif label=="2":
        train_stage(2,2200,.00007,.69,.10)
        (work/"evidence_last.pt").replace(work/"precert.pt")
        next_label="3"
    elif label=="3":
        train_stage(3,2350,.000115,.52,.12)
        next_label="bridge"
    elif label=="bridge":
        for name in ("frame_last.pt","evidence_initial.pt","evidence_last.pt"):
            (work/name).unlink(missing_ok=True)
        latent_bridge()
        next_label="4"
    elif label=="4":
        train_stage(4,2000,.00008,.54,.10)
        next_label="5"
    elif label=="5":
        (work/"bridge.pt").unlink(missing_ok=True)
        repair_certified_clean("work/canonical_last.pt",steps=1000)
        next_label="audit"
    elif label=="audit":
        audit()
        for name in ("frame_last.pt","evidence_last.pt","precert.pt","bridge.pt","cert_last.pt",
                     "canonical_last.pt","repair.pt","tailguard.pt","tailsource.pt"):
            (work/name).unlink(missing_ok=True)
        next_label="complete"
    elif label=="complete":
        print("Complete. submission/edited.pt is the selected state dictionary.")
        return
    else:
        raise ValueError("Unknown recipe phase "+label)
    progress.write_text(next_label)
    print("completed phase",label,"next",next_label,flush=True)

if __name__=="__main__":
    run_next_stage()



