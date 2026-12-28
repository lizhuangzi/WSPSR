import math
import os
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R

DEVICE = 'cuda'
YCOEF = (0.299, 0.587, 0.114)

def luminance(x):
    return (x * x.new_tensor(YCOEF).view(-1, 1, 1)).sum(-3, keepdim=True)

def bases(n):
    i = torch.arange(n, device=DEVICE)
    d = torch.cos(math.pi/n * (i+.5)[None] * i[:,None]) * math.sqrt(2/n)
    d[0] /= math.sqrt(2)
    return d

def patch_table(x, size):
    return F.unfold(x.unsqueeze(0), size, stride=2)[0].T.contiguous()

def collaborative(x, guide=None):
    # Each overlapping group of similar patches votes for every member.
    block, members = 6, 16
    h,w=x.shape[-2:]
    pad=(4,4+w%2,4,4+h%2)
    u=F.pad(x[None],pad,mode='reflect')[0]
    v=u if guide is None else F.pad(guide[None],pad,mode='reflect')[0]
    d=bases(block)
    spatial=torch.kron(d.contiguous(),d.contiguous())
    color=x.new_tensor([[1,1,1],[1,0,-1],[1,-2,1]])
    color=F.normalize(color,dim=1)
    transform=torch.kron(color.contiguous(),spatial)
    group=bases(members)
    rows=(u.shape[-2]-block)//2+1
    cols=(u.shape[-1]-block)//2+1
    index=torch.arange(rows*cols,device=DEVICE).view(rows,cols)
    coeff=patch_table(u,block) @ transform.T
    pilot=coeff if guide is None else patch_table(v,block) @ transform.T
    # Low and mid frequencies carry more reliable matching information.
    freq=torch.arange(block,device=DEVICE)
    scale=(1+.06*(freq[:,None]**2+freq[None,:]**2)).rsqrt().flatten()
    signature=(pilot.view(-1,3,block**2)*scale*x.new_tensor([1,.65,.65]).view(1,3,1)).flatten(1).contiguous()
    sums=torch.zeros_like(coeff)
    votes=torch.zeros(len(coeff),1,device=DEVICE)
    noise=7.0/255
    for r in range(0,rows,20):
        for c in range(0,cols,20):
            q=index[r:r+20,c:c+20].flatten()
            cand=index[max(r-8,0):r+28,max(c-8,0):c+28].flatten()
            dist=torch.cdist(signature[q],signature[cand])
            near=cand[dist.topk(members,largest=False,sorted=True).indices]
            grouped=group @ coeff[near]
            if guide is None:
                keep=grouped.abs()>2.65*noise
                keep[:,0,::block**2]=True
                gains=keep.float()
            else:
                power=(group @ pilot[near]).square()
                gains=power/(power+noise**2)
                gains[:,0,::block**2]=1
            restored=group.T @ (gains*grouped)
            weight=gains.square().sum((1,2)).clamp_min(1).reciprocal().view(-1,1,1)
            sums.index_add_(0,near.flatten(),(restored*weight).flatten(0,1))
            votes.index_add_(0,near.flatten(),weight.expand(-1,members,-1).flatten(0,1))
    patches=(sums/votes.clamp_min(1e-12)) @ transform
    win=torch.kaiser_window(block,periodic=False,beta=2.0,device=DEVICE)
    win=(win[:,None]*win[None,:]).flatten()
    out=F.fold((patches*win.repeat(3))[None].transpose(1,2),u.shape[-2:],block,stride=2)
    div=F.fold(win[None,:,None].expand(1,-1,len(patches)),u.shape[-2:],block,stride=2)
    return (out/div)[0,:,4:4+h,4:4+w].clamp(0,1)

def blur(x):
    weights=x.new_tensor([1,4,6,4,1])/16
    k=(weights[:,None]*weights[None,:]).expand(x.shape[0],1,5,5)
    return F.conv2d(F.pad(x[None],(2,2,2,2),mode='reflect'),k,groups=x.shape[0])[0]

def enhance(x, amount):
    # Give back contrast to fine structure, limiting excursions at strong edges.
    delta=x-blur(x)
    boost=(amount*delta).clamp(-.14,.14)
    hi=F.max_pool2d(x[None],3,1,1)[0]
    lo=-F.max_pool2d(-x[None],3,1,1)[0]
    return (x+boost).minimum(hi+.015).maximum(lo-.015).clamp(0,1)

def edge_profile(x):
    # Edge slope divided by its six-pixel step height, measured along the closer axis.
    y=luminance(x)[0]
    slopes=[]
    for v in (y,y.T):
        diff=v[:,1:]-v[:,:-1]
        mid=diff[3:-3,3:-3]
        height=v[3:-3,7:]-v[3:-3,:-7]
        a=mid.abs()
        peak=F.max_pool2d(diff.abs()[None,None],(1,7),stride=1)[0,0,3:-3]
        across=(v[6:,3:-4]-v[:-6,3:-4]).abs()
        mask=(a==peak)&(height.abs()>.12)&(height.abs()<.80)&(across<height.abs()*.35)&(mid*height>0)
        ratio=(a/(height.abs()+1e-8))[mask]
        slopes.append(ratio)
    s=torch.cat(slopes)
    return torch.quantile(s,x.new_tensor([.25,.5,.75,.90])).cpu().numpy() if len(s)>10 else np.full(4,np.nan)

def axial(x):
    p=F.pad(x[None],(1,1,1,1),mode='reflect')[0]
    return .25*(p[:,2:,1:-1]+p[:,:-2,1:-1]+p[:,1:-1,2:]+p[:,1:-1,:-2])

def sharpen(x):
    d=x-axial(x)
    boost=(.85*d+.75*(d-axial(d))).clamp(-.18,.18)
    hi=F.max_pool2d(x[None],3,1,1)[0]
    lo=-F.max_pool2d(-x[None],3,1,1)[0]
    return (x+boost).minimum(hi+.025).maximum(lo-.025).clamp(0,1)

def orient(x,code,inverse=False):
    if inverse and code&4:
        x=x.transpose(-2,-1)
    if code&1:
        x=x.flip((-1,))
    if code&2:
        x=x.flip((-2,))
    if not inverse and code&4:
        x=x.transpose(-2,-1)
    return x

def predict(net,x,codes=(0,),tile=144):
    # Discard a 32-pixel halo to reduce boundary effects at tile joins.
    _,h,w=x.shape
    out=x.new_empty(3,4*h,4*w)
    for i in range(0,h,tile):
        for j in range(0,w,tile):
            a,b=max(0,i-32),max(0,j-32)
            p=x[None,:,a:min(i+tile+32,h),b:min(j+tile+32,w)]
            avg=None
            for k in codes:
                with torch.autocast(device_type='cuda',dtype=torch.float16):
                    z=net(orient(p,k).contiguous())
                z=orient(z[0].float(),k,True)
                if avg is None:
                    avg=z.clone()
                else:
                    avg+=z
            ch,cw=min(tile,h-i)*4,min(tile,w-j)*4
            y0,x0=(i-a)*4,(j-b)*4
            out[:,4*i:4*i+ch,4*j:4*j+cw]=avg[:,y0:y0+ch,x0:x0+cw]/len(codes)
    return out

def byte(x):
    return (x.clamp(0,1)*255).round().byte()

def phase_average(x):
    c0=collaborative(x,collaborative(x))
    cs=[c0]
    for dy,dx in ((1,0),(0,1),(1,1)):
        p=F.pad(x[None],(dx,2-dx,dy,2-dy),mode='reflect')[0]
        v=collaborative(p,collaborative(p))
        cs.append(v[:,dy:dy+x.shape[1],dx:dx+x.shape[2]])
    return torch.stack(cs).mean(0)

def confident(x):
    pad=F.pad(x[None],(3,3,3,3),mode='reflect')
    var=(F.avg_pool2d(pad.square(),7,1)-F.avg_pool2d(pad,7,1).square()).clamp_min(0)
    sd=var.mean(1).sqrt()*255
    g=((sd-1.5)/4).clamp(0,1)
    return x+g*(sharpen(x)-x)

def make_pairs(net):
    hs=R.fit_hr()
    generic=[(torch.from_numpy(R.bicubic(a)).permute(2,0,1).to(DEVICE),
              torch.from_numpy(a).permute(2,0,1).to(DEVICE)) for a in hs]
    targets=[R.to_t(a) for a in R.targets()]
    src=[]
    clean=[]
    for i,x in enumerate(targets):
        c=phase_average(x)
        clean.append(c)
        label=predict(net,confident(c),codes=(0,3,5,6))
        src.append((byte(x),byte(label)))
        if i%5==4: print('prepared',i+1,'target labels',flush=True)
    reference_checks(generic, targets, clean)
    return generic, src

def sample(pairs,indices,rng,n,side):
    xs,ys=[],[]
    for _ in range(n):
        x,y=pairs[rng.choice(indices)]
        h,w=x.shape[-2:]
        i,j=rng.randint(h-side+1),rng.randint(w-side+1)
        k=rng.randint(8)
        xs.append(orient(x[:,i:i+side,j:j+side],k))
        ys.append(orient(y[:,4*i:4*(i+side),4*j:4*(j+side)],k))
    return torch.stack(xs),torch.stack(ys)

def objective(residual):
    r=residual[...,16:-16,16:-16]
    l=luminance(r)
    return .55*(l.square().mean((1,2,3))+2e-6).sqrt().mean()+.45*r.abs().mean()

def quick_scores(net,pairs,ids):
    result=[]
    for i in ids:
        x,h=pairs[i]
        vals=[]
        for fy,fx in ((.2,.25),(.7,.65)):
            a,b=int((x.shape[1]-96)*fy),int((x.shape[2]-96)*fx)
            z=net(x[None,:,a:a+96,b:b+96].float()/255)[0]
            y=h[:,4*a:4*a+384,4*b:4*b+384].float()/255
            vals.append(R.psnr_y(z[:,32:-32,32:-32],y[:,32:-32,32:-32]))
        result.append(np.mean(vals))
    return np.array(result)

TV=[3,8,13,18]
GV=list(range(32,50))

def train(net,generic,src,steps=1800):
    baseline=quick_scores(net,generic,GV)
    print('generic baseline',np.round(baseline,2),flush=True)
    print('target original vs labels',np.round(quick_scores(net,src,TV),2),flush=True)
    for p in net.parameters(): p.requires_grad_(True)
    opt=torch.optim.Adam(net.parameters(),lr=5e-5)
    rng=np.random.RandomState(1701)
    ti=[i for i in range(20) if i not in TV]
    best=-1e9
    for step in range(1,steps+1):
        lr=5e-5*(.12+.88*(1+math.cos(math.pi*(step-1)/steps))/2)
        for group in opt.param_groups: group['lr']=lr*min(1.0,step/75)
        xg,yg=sample(generic,list(range(32)),rng,6,48)
        xt,yt=sample(src,ti,rng,6,48)
        x=torch.cat((xg,xt)).float()/255
        y=torch.cat((yg,yt)).float()/255
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            z=net(x)
            loss=objective(z[:6]-y[:6])+objective(z[6:]-y[6:])
            loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step in (75,250,500,850,1250,1550,steps):
            g=quick_scores(net,generic,GV)-baseline
            t=quick_scores(net,src,TV)
            print('step',step,'loss',round(float(loss),5),'ordinary deltas',np.round(g,2),'mean',round(g.mean(),3),'source label PSNR',np.round(t,2),flush=True)
            if g.mean()>-.50 and g.min()>-1.15 and t.mean()>best:
                R.save(net,'work/finalist.pt')
                if not os.path.isfile('submission/edited.pt'):
                    R.save(net,'submission/edited.pt')
                best=t.mean()
                print('saved',step,flush=True)
    if best == -1e9:
        raise RuntimeError('No checkpoint passed the bicubic crop checks')
    for p in net.parameters(): p.requires_grad_(False)

def run():
    torch.manual_seed(1701)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    net=R.load()
    generic,src=make_pairs(net)
    train(net,generic,src)

def projected_stats(sr, x, clean):
    y=luminance(F.interpolate(sr.clamp(0,1)[None],size=x.shape[-2:],mode='bicubic',align_corners=False,antialias=True)[0])
    raw=luminance(x)
    guide=luminance(clean)
    var=(F.avg_pool2d(guide.square(),9,1)-F.avg_pool2d(guide,9,1).square()).clamp_min(0)
    flat=F.pad(var < (3.5/255)**2,(4,4,4,4)) & (guide>12/255) & (guide<243/255)
    signal=(raw-guide)[flat]
    delta=(y-guide)[flat]
    transfer=(delta*signal).sum()/(signal.square().sum()+1e-12)
    smooth=(F.avg_pool2d(y-raw,32,32).square().mean().sqrt()*255)
    # The residual from a 3 by 3 local mean measures fine variation in featureless areas.
    hp=y-F.avg_pool2d(F.pad(y,(1,1,1,1),mode='reflect'),3,1)
    slope=edge_profile(y.expand(3,-1,-1))[1]
    return [float(hp[flat].square().mean().sqrt()*255),float(transfer),float(slope),float(smooth)]

def evaluate():
    original=R.load()
    edited=R.load()
    edited.load_state_dict(torch.load('work/finalist.pt',weights_only=True,map_location='cpu'),strict=True)
    assert all(torch.isfinite(p).all() for p in edited.parameters())
    generic=[]
    for i,a in enumerate(R.fit_hr()):
        if i not in GV: continue
        x=R.to_t(R.bicubic(a))
        h=R.to_t(a)
        generic.append([R.psnr_y(net(x[None])[0],h) for net in (original,edited)])
    scores=np.array(generic)
    print('full ordinary baseline',np.round(scores[:,0],3),flush=True)
    print('full ordinary changes',np.round(scores[:,1]-scores[:,0],3),'means',scores.mean(0),flush=True)
    change=scores[:,1]-scores[:,0]
    if change.mean() < -.5 or change.min() < -1.15:
        raise RuntimeError('Candidate missed the full-image bicubic margin')
    target_stats=[]
    for i,a in enumerate(R.targets()):
        x=R.to_t(a)
        c=collaborative(x,collaborative(x))
        row=[projected_stats(net(x[None])[0],x,c) for net in (original,edited)]
        target_stats.append(row)
    t=np.array(target_stats)
    for name,ids in [('all',range(20)),('held out',TV)]:
        print('target',name,'flat HP RMS, noise transfer, normalized slope, block mean RMS',np.nanmean(t[ids,:,:],axis=0),flush=True)
    print('each flat RMS -- baseline',np.round(t[:,0,0],3),'edited',np.round(t[:,1,0],3),flush=True)



    if t[:,1,0].mean() >= t[:,0,0].mean() or t[:,1,2].mean() <= t[:,0,2].mean():
        raise RuntimeError('Candidate missed the target grain or edge check')
    R.save(edited,'submission/edited.pt')
    os.remove('work/finalist.pt')

def reference_checks(generic,observed,clean):
    reference=[x.float()/255 for x,_ in generic[:32]]
    sets=[('bicubic',reference),('source',observed),('denoised',clean),
          ('broad sharpening',[enhance(c,1.2) for c in clean]),
          ('compact sharpening with confidence',[confident(c) for c in clean])]
    for name,images in sets:
        p=R.profile([R.to_img(x) for x in images])
        print(name,'median edge slope',np.nanmean([edge_profile(x)[1] for x in images]),
              'spectrum',[round(p['lum_spectrum_'+str(i)].mean(),3) for i in range(1,7)],
              'fine RGB correlations',[round(p[k].mean(),3) for k in ('fine_corr_red_green','fine_corr_green_blue')],flush=True)

if __name__=='__main__':
    run()
    evaluate()

