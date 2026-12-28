"""Fit directional restoration weights on observed LR data and distil into RRDB."""
import math
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R

LUMA = (.299, .587, .114)
N = 64

def luminance(x):
    return (x * x.new_tensor(LUMA)[:,None,None]).sum(-3)

def patches(x):
    return x.unfold(0,N,32).unfold(1,N,32).reshape(-1,N,N)

def smooth(x, size=5):
    p=size//2
    return F.avg_pool2d(F.pad(x[None,None],(p,p,p,p),mode="circular"),size,1)[0,0]

def moment(x, guide):
    y=patches(luminance(x))
    q=patches(luminance(guide))
    win=torch.hann_window(N,device=x.device)
    def freq(p):
        return torch.fft.fft2((p-p.mean((-1,-2),keepdim=True))*win*win[:,None])
    y,q=freq(y),freq(q)
    f=torch.fft.fftfreq(N,device=x.device)
    r=(f[:,None].square()+f.square()).sqrt()
    weight=1/(y.abs().square()[:,(r>.028)&(r<.085)].mean(-1)+.03)
    def avg(u):
        return (u*weight[:,None,None]).mean(0)
    xy=avg(y*q.conj())
    return torch.stack([smooth(avg(y.abs().square())),smooth(avg(q.abs().square())),smooth(xy.real),smooth(xy.imag)])



def guide_at_half_scale(net, x):
    # Exact x2 even on odd image sizes. This operates on an observed LR image.
    h,w=x.shape[-2:]
    x=F.pad(x[None],(0,w%2,0,h%2),mode='reflect')
    small=resize(x,(x.shape[-2]//2,x.shape[-1]//2))
    return resize(net(small).clamp(0,1),x.shape[-2:])[0,:,:h,:w]

def resize(x,size):
    return F.interpolate(x,size=size,mode='bicubic',antialias=True,align_corners=False)

def aggregate(rows):
    s=torch.stack(rows)
    p=s[:,0].clamp_min(1e-12)
    q=s[:,1].clamp_min(1e-12)
    rho=(torch.complex(s[:,2],s[:,3])/(p*q).sqrt()).mean(0)
    return p.log().median(0).values, (p/q).log().median(0).values, rho

def frequencies():
    f=torch.fft.fftfreq(N,device='cuda')
    return (f[:,None].square()+f.square()).sqrt()

def make_filter(response):
    # Window the direct restoration taps for a local, reflection-padded operation.
    p=10
    taps=torch.fft.fftshift(torch.fft.ifft2(response).real)
    taps=taps[N//2-p:N//2+p+1,N//2-p:N//2+p+1]
    win=torch.hann_window(2*p+3,periodic=False,device=taps.device)[1:-1].sqrt()
    taps=taps*win[:,None]*win
    taps[p,p]+=response[0,0].real-taps.sum()
    return taps.flip((0,1))[None,None].repeat(3,1,1,1)

def filtered(x,weights):
    n=weights.shape[-1]//2
    return F.conv2d(F.pad(x[None],(n,n,n,n),mode='reflect'),weights,groups=3)[0]

def calibration(net, targets, references):
    # Fit only a target -> canonical correction. All spectra come from real inputs.
    guides=[guide_at_half_scale(net,x) for x in targets]
    src=[moment(x,q) for x,q in zip(targets[:16],guides)]
    ref=[moment(x,guide_at_half_scale(net,x)) for x in references]
    s,ratio,sc=aggregate(src)
    b,_,bc=aggregate(ref)
    sym=(-torch.arange(N,device=s.device))%N
    # Natural anisotropy varies with scene; impose reflection symmetry on the reference.
    b=(b+b[:,sym]+b.T+b.T[:,sym])*.25
    bc=(bc.real+bc.real[:,sym]+bc.real.T+bc.real.T[:,sym])*.25
    radius=frequencies()
    ramp=((radius-.045)/.085).clamp(0,1)
    delta=(b-s)*.5
    # Robust normalization pins the contrast of broad structure.
    delta=delta-delta[(radius>.028)&(radius<.09)].median()
    gain=(delta.clamp(math.log(.35), math.log(2.35))*.92*ramp).exp()
    # Relative to a registered coarser SR guide, correct only repeatable phase.
    phase=-sc.angle()*((sc.abs()-.07)/.18).clamp(0,1)
    trust=(sc.abs()/bc.clamp_min(.05)).clamp(.20,1)
    trust=1-.78*(1-trust)*ramp
    a=torch.polar(gain*trust,phase*ramp)
    # Borrow the component predictable from broader contours when coherence is lost.
    cross_target=(ratio*.5).exp()*sc
    cross_goal=(ratio*.5).exp()*gain*bc
    g=(cross_goal-a*cross_target)*ramp*.82
    g=g/(g.abs()/2.0).clamp_min(1)
    a[0,0]=1
    g[0,0]=0
    kernel,guide_kernel=make_filter(a),make_filter(g)
    restored=[(.16*x+.84*(filtered(x,kernel)+filtered(q,guide_kernel))).clamp(0,1) for x,q in zip(targets,guides)]
    idx=torch.arange(4,33,4,device=s.device)
    print('direct gain (+diag)',gain[idx,idx].cpu().numpy().round(2),
          '(-diag)',gain[idx,-idx].cpu().numpy().round(2),flush=True)
    # Inspect two midband directions on four unused scenes with a fresh guide.
    def traits(xs):
        rows=[moment(x,guide_at_half_scale(net,x)) for x in xs]
        power,_,co=aggregate(rows)
        i=torch.arange(11,18,device=s.device)
        return [round(float(((power[i,-i]-power[i,i])*10/math.log(10)).mean()),2),
                round(float(co[18,18].abs()),3)]
    print('direction gap dB, diagonal coherence: ref, raw, restored',
          traits(references[:12]),traits(targets[16:]),traits(restored[16:]),flush=True)
    return restored

def inputs():
    high=R.fit_hr()
    generic=[R.to_t(R.bicubic(x)) for x in high]
    return [R.to_t(x) for x in R.targets()],generic,high


def bytes_image(x):
    return x.clamp(0,1).mul(255).round().to(torch.uint8)

def teacher_labels(net,corrected):
    labels=[]
    for x in corrected:
        # Four spatial views suppress orientation preferences of the pretrained predictor.
        out=0
        for flip,transpose in [(False,False),(True,False),(False,True),(True,True)]:
            t=x.flip([-1]) if flip else x
            if transpose:
                t=t.transpose(-1,-2)
            v=net(t[None])[0]
            if transpose:
                v=v.transpose(-1,-2)
            if flip:
                v=v.flip([-1])
            out=out+v
        labels.append(bytes_image(out/4))
    return labels

def preliminary(net,targets,generic,hr):
    # A small readout-only fallback available before teacher-label generation.
    gram,rhs=R._new(64,3)
    features=[]
    head=net.model[10]
    hook=head.register_forward_pre_hook(lambda module,args: features.append(args[0]))
    internal=[]
    for x in targets[:16]:
        h,w=x.shape[-2:]
        y=bytes_image(x[:,:h//4*4,:w//4*4])
        raw=y.permute(1,2,0).contiguous().cpu().numpy()
        internal.append((R.to_t(R.bicubic(raw)),y))
    for x,y in internal+list(zip(generic[:30],hr[:30])):
        h,w=x.shape[-2:]
        i,j=max(0,h//2-32),max(0,w//2-32)
        patch=x[:,i:i+64,j:j+64]
        ref=y[:,4*i:4*(i+patch.shape[1]),4*j:4*(j+patch.shape[2])].float()/255
        pred=net(patch[None])[0]
        R._gram(gram,rhs,features.pop(),ref-pred)
    hook.remove()
    R._add(head,.25*R._solve(gram,rhs,.005))
    R.save(net,"submission/edited.pt")
    print('saved preliminary readout',flush=True)

def measure(teacher, model, images):
    rows=[]
    for x in images:
        sr=model(x[None])[0].clamp(0,1)
        y=resize(sr[None],x.shape[-2:])[0].clamp(0,1)
        stats=moment(y,guide_at_half_scale(teacher,y))
        i=torch.arange(11,18,device=x.device)
        p=stats[0].clamp_min(1e-12)
        gap=10*(p[i,-i].log10()-p[i,i].log10()).mean()
        corr=torch.complex(stats[2],stats[3])/(stats[0]*stats[1]).sqrt().clamp_min(1e-12)
        drift=255*luminance(y-x).mean()
        rows.append([float(gap),float(corr[18,18].abs()),float(drift)])
    return np.array(rows)

def assessment(net, lows, refs, full=False):
    scores=[]
    for x,y in zip(lows,refs):
        if not full:
            h,w=x.shape[-2:]
            i,j=h//2-56,w//2-56
            x=x[:,i:i+112,j:j+112]
            y=y[:,4*i:4*(i+112),4*j:4*(j+112)]
        scores.append(R.psnr_y(net(x[None])[0],y.float()/255))
    return np.array(scores)

def draw(rng,lo,hi,n,side,augment):
    xs,ys=[],[]
    for _ in range(n):
        k=rng.randint(len(lo))
        x,y=lo[k],hi[k]
        h,w=x.shape[-2:]
        i,j=rng.randint(h-side+1),rng.randint(w-side+1)
        x=x[:,i:i+side,j:j+side]
        y=y[:,4*i:4*(i+side),4*j:4*(j+side)]
        if augment:
            if rng.rand()<.5:
                x,y=x.flip([-1]),y.flip([-1])
            if rng.rand()<.5:
                x,y=x.transpose(-1,-2),y.transpose(-1,-2)
        xs.append(x)
        ys.append(y)
    return torch.stack(xs),torch.stack(ys).float()/255

def train(net,tar,labels,gen,hr,replay,base_g,base_t,best):
    rng=np.random.RandomState(212)
    # Protect the bulk of the pretrained trunk; tune its entry and exit blocks together with both heads.
    params=[]
    for n,p in net.named_parameters():
        parts=n.split('.')
        if parts[1]!='1' or int(parts[3]) in [0,1,21,22,23]:
            p.requires_grad_(True)
            params.append(p)
    opt=torch.optim.Adam(params,lr=5e-5)
    total=1700
    for step in range(1,total+1):
        t,yt=draw(rng,tar[:16],labels[:16],6,48,False)
        g,yg=draw(rng,gen[:30],replay,4,48,True)
        with torch.enable_grad():
            pred=net(torch.cat([t,g]))
            def discrepancy(a,b):
                d=(a-b)[...,12:-12,12:-12]
                y=luminance(d)
                # Mixed absolute and squared terms put extra weight on misplaced strong contours.
                return .55*d.abs().mean()+.45*y.abs().mean()+2.0*y.square().mean()
            loss=.66*discrepancy(pred[:len(t)],yt)+.34*discrepancy(pred[len(t):],yg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.param_groups[0]['lr']=6e-5*(.15+.85*.5*(1+math.cos(math.pi*(step-1)/total)))
        opt.step()
        if step in [150,500,950,1350,total]:
            gd=assessment(net,gen[30:],hr[30:])-base_g
            td=assessment(net,tar[16:],labels[16:])-base_t
            print('step',step,'generic mean, min',gd.mean(),gd.min(),'target proxy delta',td.round(2),flush=True)
            merit=td.mean()+.25*gd.mean()
            if gd.mean()>-.55 and np.quantile(gd,.1)>-1.25 and merit>best:
                best=merit
                R.save(net,"submission/edited.pt")
                print('saved checkpoint',step,flush=True)
    for p in params:
        p.requires_grad_(False)

def main():
    torch.manual_seed(212)
    # TF32 convolutions match the pretrained model's normal GPU execution.
    torch.backends.cudnn.allow_tf32=True
    net=R.load()
    tar,gen,high=inputs()
    hr=[torch.from_numpy(x).to('cuda').permute(2,0,1) for x in high]
    early=R.load()
    preliminary(early,tar,gen,hr)
    corrected=calibration(net,tar,gen[:30])
    print('preparing training labels',flush=True)
    labels=teacher_labels(net,corrected)
    base_g=assessment(net,gen[30:],hr[30:])
    base_t=assessment(net,tar[16:],labels[16:])
    base_all=assessment(net,tar,labels,full=True)
    base_full=assessment(net,gen[30:],hr[30:],full=True)
    print('baseline full generic',base_full.round(3),'target proxy',base_all.round(3),flush=True)
    pg=assessment(early,gen[30:],hr[30:])-base_g
    pt=assessment(early,tar[16:],labels[16:])-base_t
    print('preliminary generic and target proxy deltas',pg.mean(),pt.mean(),flush=True)
    del early
    # Retain the original response on ordinary images while using genuine HR detail.
    replay=[bytes_image(.65*y.float()/255+.35*net(x[None])[0].clamp(0,1))
            for x,y in zip(gen[:30],hr[:30])]
    train(net,tar,labels,gen,hr,replay,base_g,base_t,pt.mean()+.25*pg.mean())
    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True),strict=True)
    gt=assessment(net,gen[30:],hr[30:],full=True)
    tt=assessment(net,tar,labels,full=True)
    print('final full generic delta',(gt-base_full).round(3),'mean',np.mean(gt-base_full),'absolute',gt.mean())
    print('final full target proxy delta',(tt-base_all).round(3),'mean holdout',np.mean((tt-base_all)[16:]),'absolute holdout',tt[16:].mean())
    original=R.load()
    ordinary=measure(original,original,gen[30:])
    before=measure(original,original,tar)
    after=measure(original,net,tar)
    print('direction gap, coarse coherence, Y drift: reference',ordinary.mean(0),
          'target original',before.mean(0),'target edit',after.mean(0),
          'reserved original/edit',before[16:].mean(0),after[16:].mean(0))
    print('target per-image gap original',before[:,0].round(2),'edited',after[:,0].round(2))
    print('maximum absolute target Y drift in codes',abs(after[:,2]).max())
if __name__=='__main__':
    main()


