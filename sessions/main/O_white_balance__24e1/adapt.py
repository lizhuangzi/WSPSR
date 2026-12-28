import math
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade, GAINS, POWER


def packet(im):
    return torch.as_tensor(np.ascontiguousarray(im),device='cuda').permute(2,0,1)


def batch(images):
    return torch.stack(images).to(dtype=torch.float32,memory_format=torch.channels_last)/255


def model():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return R.load().to(memory_format=torch.channels_last)


def pair(h):
    lr = packet(R.bicubic(h))
    # Select some quiet clean patches explicitly. The low band residual is an
    # inexpensive proxy for the difficulty of predicting this part of the HR.
    y = (lr.float()*lr.new_tensor([.299,.587,.114],dtype=torch.float32)[:,None,None]).sum(0)[None,None]
    high = (y-F.avg_pool2d(F.pad(y,(1,1,1,1),mode='reflect'),3,1)).abs()
    energies = F.avg_pool2d(high,48,stride=16)[0,0]
    places = (energies <= torch.quantile(energies.flatten(),.15)).nonzero().cpu().numpy()*16
    return (packet(h),packet(degrade(h)),lr,places)


def dataset():
    training, valid = [], []
    rng = np.random.RandomState(715)
    for i,im in enumerate(R.fit_hr()):
        h = np.ascontiguousarray(im[:im.shape[0]//8*8,:im.shape[1]//8*8])
        if i>=40:
            valid.append((h,degrade(h),R.bicubic(h)))
            continue
        item = pair(h)
        training.append(item)
        c = item[0].float()/255
        gain = c.new_tensor([rng.uniform(.93,1.07),1.,rng.uniform(.93,1.07)])[:,None,None]
        c = (c.pow(rng.uniform(.91,1.10))*gain*rng.uniform(.93,1.07)).clamp(0,1)
        # Give both domains examples of quiet areas, monochrome art and colored flat fills.
        if i%4==0:
            c = (c*c.new_tensor([.299,.587,.114])[:,None,None]).sum(0,keepdim=True).expand_as(c)
        if i%4==1:
            small = F.interpolate(c[None],scale_factor=1/16,mode='area')
            c = F.interpolate((small*24).round()/24,size=c.shape[-2:],mode='nearest')[0]
        if i%4==2:
            c = F.interpolate(F.interpolate(c[None],scale_factor=.125,mode='area'),size=c.shape[-2:],mode='bilinear',align_corners=False)[0]
        training.append(pair(R.to_img(c)))
    return training,valid,[packet(v) for v in R.targets()]


def predict(net, im):
    x = (packet(im).float()/255)[None].contiguous(memory_format=torch.channels_last)
    h,w = im.shape[:2]
    out = x.new_empty(3,4*h,4*w)
    for y in range(0,h,144):
        for col in range(0,w,144):
            end,right = min(h,y+144),min(w,col+144)
            top,left = max(0,y-24),max(0,col-24)
            p = net(x[:,:,top:min(h,end+24),left:min(w,right+24)])[0]
            out[:,4*y:4*end,4*col:4*right]=p[:,4*(y-top):4*(end-top),4*(col-left):4*(right-left)]
    return out


def evaluate(net,valid):
    scores=[]
    for h,source,clean in valid:
        truth=R.to_t(h)
        scores.append([R.psnr_y(predict(net,v),truth) for v in (source,clean)])
    return np.asarray(scores)


def oriented(p,flip,transpose):
    if flip:
        p=p.flip(flip)
    return p.transpose(1,2) if transpose else p


def crops(rng,training,real):
    xs,ys=[],[]
    for j in range(12):
        if j<10:
            i=2*rng.randint(40)+int(rng.rand()<.30)
            h,source,clean,quiet=training[i]
            v=clean if j<4 else source
        else:
            v=real[rng.randint(len(real))]
        y,x=[rng.randint(n-48+1) for n in v.shape[-2:]]
        if j==0:
            y,x=quiet[rng.randint(len(quiet))]
        flip=[a for a in (1,2) if rng.randint(2)]
        tr=rng.randint(2)
        xs.append(oriented(v[:,y:y+48,x:x+48],flip,tr))
        if j<10:
            ys.append(oriented(h[:,4*y:4*(y+48),4*x:4*(x+48)],flip,tr))
    return batch(xs),batch(ys)


def forward_real(sr):
    small=F.interpolate(sr,scale_factor=.25,mode='bicubic',align_corners=False,antialias=True)
    gain=sr.new_tensor(GAINS)[None,:,None,None]
    return (small.clamp(1e-7,1).pow(POWER)*gain).clamp(0,1)


def acceptable(delta):
    clean=delta[:,1]
    return clean.mean()>=-.55 and np.sort(clean)[:3].mean()>=-1.5 and clean.min()>=-3.5


def optimize(net,teacher,training,valid,real,base,steps,rate,seed,best,protect_flat):
    rng=np.random.RandomState(seed)
    params=list(net.parameters())
    for p in params:
        p.requires_grad_(True)
    opt=torch.optim.Adam(params,lr=rate,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=512)
    w=torch.tensor([.299,.587,.114],device='cuda').view(1,3,1,1)
    clean_multiplier=1.
    for step in range(1,steps+1):
        X,Y=crops(rng,training,real)
        if protect_flat:
            # A clean low-contrast region can have exactly the apparent cast of
            # the source. Anchor such regions across a range of actual colors.
            slot=1
            donor=rng.randint(4,12)
            color=X[donor,:,rng.randint(48),rng.randint(48)][:,None,None].clone()
            mean=X[slot].mean((1,2),keepdim=True)
            contrast=rng.uniform(0,.18)
            X[slot]=((color+contrast*(X[slot]-mean)).clamp(0,1)*255).round()/255
            Y[slot]=((color+contrast*(Y[slot]-mean)).clamp(0,1)*255).round()/255
        with torch.autocast('cuda',dtype=torch.float16):
            anchor=teacher(X[:4]).float()
            with torch.enable_grad():
                sr=net(X).float()
        with torch.enable_grad():
            err=(sr[:10]-Y)[:,:,8:-8,8:-8]
            mse=(w*err).sum(1).square().mean((1,2))
            ref_mse=(w*(anchor-Y[:4])[:,:,8:-8,8:-8]).sum(1).square().mean((1,2))
            photo=.55*err.abs().mean()+.018*(mse+3e-5).log().mean()
            relative=(mse[:4]+4e-6).log()-(ref_mse+4e-6).log()
            preservation=.035*(relative-.045).relu().mean()
            anch=(sr[:4]-anchor)[:,:,8:-8,8:-8].abs().mean()
            cycle=(forward_real(sr[10:])-X[10:])[:,:,4:-4,4:-4].abs().mean()
            loss=photo+preservation+.14*anch+.13*cycle
            if protect_flat:
                drift=(w*(sr[:4]-anchor)[:,:,8:-8,8:-8]).sum(1,keepdim=True)
                drift=F.avg_pool2d(drift,16,16).abs().mean((1,2,3))
                guard=preservation+.14*anch+.025*(drift/(ref_mse+1.2e-5).sqrt()).mean()
                loss=photo+.06*cycle+clean_multiplier*guard
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.param_groups[0]['lr']=rate*(.07+.93*(1+math.cos(math.pi*(step-1)/steps))/2)
        scaler.step(opt)
        scaler.update()
        if step%200==0:
            print('train',seed,step,'loss',round(loss.item(),4),'cycle',round(cycle.item(),4),flush=True)
        if step in (100,600) or step%1000==0 or step==steps:
            delta=evaluate(net,valid)-base
            print('validation',seed,step,'mean',np.round(delta.mean(0),3),'by image',np.round(delta,2).tolist(),flush=True)
            if protect_flat:
                excess=-delta[:,1].mean()-.40
                clean_multiplier=float(np.clip(clean_multiplier*np.exp(np.clip(.65*excess,-.3,.8)),.7,8.))
                print('clean loss multiplier',round(clean_multiplier,3),flush=True)
            if acceptable(delta) and delta[:,0].mean()>best:
                best=delta[:,0].mean()
                R.save(net,'submission/edited.pt')
                print('accepted',seed,step,best,flush=True)
            elif not acceptable(delta) and (step==steps or (step==100 and best==0)):
                candidate = {k:v.detach().clone() for k,v in net.state_dict().items()}
                previous = torch.load('submission/edited.pt',map_location='cuda',weights_only=True)
                for alpha in (.5,.25,.1):
                    net.load_state_dict({k:previous[k].lerp(v,alpha) for k,v in candidate.items()})
                    blended=evaluate(net,valid)-base
                    print('blend',alpha,np.round(blended.mean(0),3),np.round(blended[:,1],2),flush=True)
                    if acceptable(blended):
                        if blended[:,0].mean()>best:
                            best=blended[:,0].mean()
                            R.save(net,'submission/edited.pt')
                        break
                net.load_state_dict(candidate)
    for p in params:
        p.requires_grad_(False)
    return best


def run_stage(index):
    torch.manual_seed(112)
    net,teacher=model(),model()
    training,valid,real=dataset()
    base=evaluate(teacher,valid)
    print('baseline',np.round(base.mean(0),4),flush=True)
    if index==0:
        R.save(net,'submission/edited.pt')
        best=0.
    else:
        net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
        best=(evaluate(net,valid)-base)[:,0].mean()
    steps,rate,seed=SCHEDULE[index]
    optimize(net,teacher,training,valid,real,base,steps,rate,seed,best,protect_flat=(index==1))


SCHEDULE = [(3200, 8e-5, 701), (3200, 4e-5, 702)]



def tune_readout(gains=(.4,.8,1.)):
    net,teacher=model(),model()
    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    training,valid,_=dataset()
    base=evaluate(teacher,valid)
    initial=evaluate(net,valid)-base
    best=initial[:,0].mean()
    print('before last layer',initial.mean(0),flush=True)
    conv=net.model[10]
    features=[]
    hook=conv.register_forward_pre_hook(lambda m,args:features.append(args[0]))
    g,b=R._new(conv.in_channels,1)
    rng=np.random.RandomState(821)
    gen=torch.Generator(device='cuda').manual_seed(821)
    w=torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    for step in range(320):
        xs,ys=[],[]
        for j in range(6):
            i=2*rng.randint(40)+int(rng.rand()<.25)
            h,source,clean,quiet=training[i]
            v=clean if j<3 else source
            y,x=[rng.randint(n-48+1) for n in v.shape[-2:]]
            if j==0:
                y,x=quiet[rng.randint(len(quiet))]
            xs.append(v[:,y:y+48,x:x+48])
            ys.append(h[:,4*y:4*(y+48),4*x:4*(x+48)])
        sr=net(batch(xs))
        err=((batch(ys)-sr)*w).sum(1)
        pwt=(err[:,8:-8,8:-8].square().mean((1,2))+4e-5).reciprocal()
        feature=features.pop().permute(0,2,3,1)
        yy,xx=torch.randint(8,184,(2,6,640),generator=gen,device='cuda')
        ids=torch.arange(6,device='cuda')[:,None]
        z=torch.stack([feature[ids,yy+dy,xx+dx] for dy in (-1,0,1) for dx in (-1,0,1)],-1).flatten(2)
        z=torch.cat((z,torch.ones_like(z[:,:,:1])),2).double()
        target=err[ids,yy,xx].double()[:,:,None]
        wt=pwt.double()[:,None,None]
        b+=(z.transpose(1,2)@(wt*target)).sum(0)
        wt[:3]*=2.5
        g+=(z.transpose(1,2)@(wt*z)).sum(0)
    hook.remove()
    delta=R._solve(g,b,3e-4).flatten()
    orig=conv.weight.clone(),conv.bias.clone()
    for gain in gains:
        conv.weight.copy_(orig[0]+gain*delta[:-1].float().reshape(1,conv.in_channels,3,3))
        conv.bias.copy_(orig[1]+gain*delta[-1].float())
        scores=evaluate(net,valid)-base
        print('last layer',gain,np.round(scores.mean(0),4),np.round(scores[:,1],3),flush=True)
        if acceptable(scores) and scores[:,0].mean()>best:
            best=scores[:,0].mean()
            R.save(net,'submission/edited.pt')
            print('accepted last layer',gain,flush=True)



def verify():
    original,edited=model(),model()
    weights=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    result=edited.load_state_dict(weights,strict=True)
    print('state dict',result,'parameters',sum(p.numel() for p in edited.parameters()),
          'finite',all(torch.isfinite(p).all().item() for p in edited.parameters()),flush=True)
    valid=[]
    for im in R.fit_hr()[40:]:
        h=np.ascontiguousarray(im[:im.shape[0]//8*8,:im.shape[1]//8*8])
        valid.append((h,degrade(h),R.bicubic(h)))
    b,v=evaluate(original,valid),evaluate(edited,valid)
    print('whole-image scores [original model, edited model, original bicubic, edited bicubic]',
          np.round(np.stack([b[:,0],v[:,0],b[:,1],v[:,1]],1),3).tolist(),flush=True)
    print('whole-image means',np.round(b.mean(0),4),np.round(v.mean(0),4),'gain',np.round((v-b).mean(0),4),flush=True)
    arr=[]
    for im in R.targets():
        obs=R.to_t(im)
        row=[]
        for net in (original,edited):
            out=predict(net,im).clamp(0,1)
            replay=R.to_t(degrade(R.to_img(out)))
            row.append(R.psnr_y(replay,obs,border=8))
            row.extend(((out.mean((1,2))-obs.mean((1,2)))*255).tolist())
        arr.append(row)
    a=np.asarray(arr)
    print('20 source full image means [cycle,delta R,G,B] before and after',np.round(a.mean(0),3),
          'per-image cycle gains',np.round(a[:,4]-a[:,0],2),flush=True)

def edge_exponents(im, gain):
    x=R.to_t(im)[None]*255
    x=F.unfold(x,6,stride=4)[0].T.reshape(-1,3,36)
    lum=(x*x.new_tensor([.299,.587,.114])[None,:,None]).sum(1)
    order=lum.argsort(-1)[:,None,:].expand_as(x)
    x=x.gather(2,order)
    lows=x[:,:,:5].mean(2)
    highs=x[:,:,-5:].mean(2)
    ok=((highs-lows).abs()>12).all(1)&(x.amin((1,2))>3)&(x<x.new_tensor(gain)[None,:,None]-2).all(2).all(1)
    x=x[ok]
    if len(x)==0:
        return []
    def phases(q):
        u=(x/255).pow(q)
        lo=u[:,:,:5].mean(2,keepdim=True)
        hi=u[:,:,-5:].mean(2,keepdim=True)
        return (u-lo)/(hi-lo)
    f=phases(1.)
    # Remove each sample's common unknown mixing fraction; changing the inverse tone
    # changes that fraction differently for channels at different exposure levels.
    centered=lambda v:v-v.mean(1,keepdim=True)
    res=centered(f)
    jac=centered((phases(1.1)-phases(.9))/.2)
    jac2=jac.square().mean((1,2))
    q=1-(jac*res).mean((1,2))/jac2.clamp_min(1e-9)
    floor=(res+(q-1)[:,None,None]*jac).square().mean((1,2)).sqrt()
    valid=(jac2.sqrt()>.011)&(floor<.032)
    return q[valid].cpu().numpy().tolist()

def diagnose():
    R.compare(degrade,n=20)
    target=R.targets()
    print('Source red caps', [int(packet(v)[0].max()) for v in target],flush=True)
    train=R.fit_hr(35)
    for label,images,gain in [('clean',[R.bicubic(h) for h in train],[255]*3),
                              ('modeled',[degrade(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in train],[233,255,255]),
                              ('source',R.targets(),[233,255,255])]:
        rows=[edge_exponents(im,gain) for im in images]
        p=np.concatenate([np.array(v) for v in rows if len(v)])
        print('edge inverse',label,len(p),np.quantile(p,[.1,.25,.5,.75,.9]),'by image', [round(float(np.median(a)),3) if a else None for a in rows],flush=True)


def sensitivity():
    teacher,student=model(),model()
    student.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    changes=[]
    for im in R.fit_hr()[40:]:
        h=np.ascontiguousarray(im[:im.shape[0]//8*8,:im.shape[1]//8*8])
        x=R.to_t(h)
        gain=x.new_tensor(GAINS)[:,None,None]
        # Use the same floating point spatial kernel as the submitted model.
        lr=x[None]
        lr=torch.cat((lr[:,:,:8].flip([2]),lr,lr[:,:,-8:].flip([2])),2)
        lr=torch.cat((lr[:,:,:,:8].flip([3]),lr,lr[:,:,:,-8:].flip([3])),3)
        lr=F.interpolate(lr,scale_factor=.25,mode='bicubic',align_corners=False,antialias=True)[0,:,2:-2,2:-2].clamp(0,1)
        variants=[R.to_img(lr.pow(p)*gain) for p in (1.,1.12,1.40)]
        variants.append(R.bicubic(R.to_img(x.pow(POWER)*gain)))
        row=[]
        for v in variants:
            row.append(R.psnr_y(predict(student,v),x)-R.psnr_y(predict(teacher,v),x))
        changes.append(row)
    print('transfer sensitivity: power 1.00, 1.12, 1.40, and response-before-resize',
          np.round(np.mean(changes,0),3),flush=True)


def scene_weights(net, teacher, data):
    # Estimate a whole-scene error floor on spatially distributed training crops.
    stats=[]
    w=torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    for h,source,clean,_ in data:
        spots=[(int(f*(clean.shape[1]-48)),int(g*(clean.shape[2]-48)))
               for f,g in ((.15,.15),(.15,.85),(.5,.5),(.85,.15),(.85,.85))]
        truth=batch([h[:,4*y:4*y+192,4*x:4*x+192] for y,x in spots])
        error=[]
        for m,v in ((teacher,clean),(net,source)):
            inp=batch([v[:,y:y+48,x:x+48] for y,x in spots])
            with torch.autocast('cuda',dtype=torch.float16):
                pred=m(inp).float()
            residual=(w*(pred.clamp(0,1)-truth)).sum(1)[:,12:-12,12:-12]
            error.append(float(residual.square().mean()))
        stats.append(error)
    mse=np.array(stats)
    return np.clip(.001/(mse+2e-5),.08,24.0)


def target_consistency(net,real):
    values=[]
    for im in real:
        h,w=im.shape[1:]
        y,x=(h-96)//2,(w-96)//2
        crop=im[:,y:y+96,x:x+96]
        observation=crop.float()/255
        output=net(batch([crop]))[0]
        replay=R.to_t(degrade(R.to_img(output)))
        values.append(R.psnr_y(replay,observation,border=8))
    return np.mean(values)


def refine_output():
    net,teacher=model(),model()
    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    data,valid,real=dataset()
    weights=scene_weights(net,teacher,data)
    base=evaluate(teacher,valid)
    initial=evaluate(net,valid)-base
    best=initial[:,0].mean()
    consistency=target_consistency(net,real)
    print('head initial',np.round(initial.mean(0),3),'target consistency',consistency,flush=True)
    blocks=[net.model[1].sub[23],net.model[3],net.model[6],net.model[8],net.model[10]]
    params=[p for block in blocks for p in block.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt=torch.optim.Adam(params,lr=4e-5,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=256)
    rng=np.random.RandomState(914)
    w=torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    clean_strength=1.
    steps=2200
    for step in range(1,steps+1):
        xs,ys,clean_inputs,importance=[],[],[],[]
        for j in range(12):
            i=2*rng.randint(40)+int(rng.rand()<.20)
            h,source,clean,quiet=data[i]
            y,x=[rng.randint(n-48+1) for n in clean.shape[-2:]]
            if j==0:
                y,x=quiet[rng.randint(len(quiet))]
            v=clean if j<6 else source
            a=v[:,y:y+48,x:x+48]
            common=clean[:,y:y+48,x:x+48]
            b=h[:,4*y:4*(y+48),4*x:4*(x+48)]
            flip=[axis for axis in (1,2) if rng.randint(2)]
            tr=rng.randint(2)
            xs.append(oriented(a,flip,tr))
            ys.append(oriented(b,flip,tr))
            clean_inputs.append(oriented(common,flip,tr))
            importance.append(weights[i,int(j>=6)])
        X,Y=batch(xs),batch(ys)
        iw=w.new_tensor(importance)
        with torch.autocast('cuda',dtype=torch.float16):
            correct=teacher(batch(clean_inputs)).float()
            with torch.enable_grad():
                sr=net(X).float()
        with torch.enable_grad():
            err=(sr-Y)[:,:,12:-12,12:-12]
            dy=(w*err).sum(1)
            mse=dy.square().mean((1,2))
            teacher_dy=(w*(sr-correct)[:,:,12:-12,12:-12]).sum(1)
            teacher_mse=teacher_dy.square().mean((1,2))
            source=(iw[6:]*(mse[6:]+.30*teacher_mse[6:])).mean()
            clean=(iw[:6]*(mse[:6]+2.0*teacher_mse[:6])).mean()
            loss=source+clean_strength*clean+.006*err.abs().mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params,.5)
        opt.param_groups[0]['lr']=4e-5*(.05+.95*(1+math.cos(math.pi*(step-1)/steps))/2)
        scaler.step(opt)
        scaler.update()
        if step%400==0:
            print('head fit',step,round(loss.item(),6),flush=True)
        if step in (500,1200,2200):
            delta=evaluate(net,valid)-base
            con=target_consistency(net,real)
            print('head validation',step,np.round(delta.mean(0),3),'clean',np.round(delta[:,1],2),'cycle',round(con,2),flush=True)
            if acceptable(delta) and delta[:,0].mean()>best and con>=consistency-.35:
                best=delta[:,0].mean()
                R.save(net,'submission/edited.pt')
                print('accepted head',step,flush=True)
            clean_strength=float(np.clip(clean_strength*np.exp(np.clip(-delta[:,1].mean()-.40,-.3,1.)),.6,8))

if __name__ == '__main__':
    from pathlib import Path
    marker = Path('work/adapt-progress.txt')
    index = int(marker.read_text()) if marker.exists() else 0
    if index == 0:
        diagnose()
    if index < len(SCHEDULE):
        run_stage(index)
    elif index == len(SCHEDULE):
        tune_readout()
    elif index == len(SCHEDULE)+1:
        tune_readout(gains=(.2,))
        refine_output()
        verify()
        sensitivity()
    else:
        print('Adaptation complete.')
        raise SystemExit(0)
    temporary = marker.with_suffix('.next')
    temporary.write_text(str(index+1))
    temporary.replace(marker)
    print('Completed adaptation phase', index+1, 'of', len(SCHEDULE)+2, flush=True)

