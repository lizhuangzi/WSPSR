"""Optional reproduction of the unpaired diagnostics and held-out checks."""
import cv2
import numpy as np
import torch
import resolve as R
from degrade import degrade


def profile_target():
    a=R.targets()[0]
    print('target shape',a.shape,'zero red',int((a[:,:,0]==0).sum()))
    target=R.profile([a])
    original=R.profile([R.bicubic(h) for h in R.fit_hr(24)])
    for k in target:
        print(k,'target',round(target[k][0],3),'bicubic median',round(np.median(original[k]),3))
    d=R.to_t(a)*255
    for axis in (1,2):
        v=d.diff(dim=axis).abs().mean(0)
        if axis==1:v=v.T
        print('8-pixel difference means',[round(float(v[:,7+i::8].mean()),3) for i in range(8)])



def edge_widths():
    import resolve as R, numpy as np, torch
    import torch.nn.functional as F
    torch.set_grad_enabled(True)
    t=R.to_t(R.targets()[0]).double()
    # Manually localize near-planar edges, then locate peak gradients per row within narrow tolerance.
    def strip(data,r1,r2,c1,c2):
     r=torch.arange(r1,r2,device='cuda')
     k=(c1+(r-r1)*(c2-c1)/(r2-r1)).round().long()
     o=torch.arange(-8,9,device='cuda')
     v=data[:,r[:,None],k[:,None]+o].permute(1,0,2)
     dif=(v[:,:,1:]-v[:,:,:-1]).square().sum(1)
     j=dif[:,5:11].argmax(1)+5
     return data[:,r[:,None],(k+j-8)[:,None]+o].permute(1,0,2)
    # Also auto-collect stationary straight sharp edges (flat endpoints both sides).
    def other(data):
     p=data.unfold(2,17,1).permute(1,2,0,3)[::2]
     endpoints=torch.stack([p[:,:,:,:4].mean(-1),p[:,:,:,-4:].mean(-1)])
     delta=endpoints[1]-endpoints[0]
     mask=(delta.square().sum(-1)>.15)&((endpoints[0]-p[:,:,:,4]).abs().amax(-1)<.025)&((endpoints[1]-p[:,:,:,-5]).abs().amax(-1)<.025)
     err=torch.maximum(p[:,:,:,:4].std(-1),p[:,:,:,-4:].std(-1)).amax(-1)
     j=torch.diff(p,dim=-1).square().sum(-2).argmax(-1)
     return p[mask&(err<.014)&(j==8)]
    groups=[strip(t,222,280,209,188),other(t),other(t.transpose(1,2))]
    def fit(v,family,exp):
     # fixed endpoint colors, fit each edge shift and width, shared across channels or independent offsets
     def inv(z):
      z=z.clamp(1e-8,1-1e-8)
      if family=='logit':return torch.sigmoid(torch.logit(z)/exp)
      if family=='smooth':return .5-torch.sin(torch.asin(1-2*z)/3)
      if family=='gamma':return z**(1./exp)
      return z
     def fw(z):
      z=z.clamp(1e-8,1-1e-8)
      if family=='logit':return torch.sigmoid(torch.logit(z)*exp)
      if family=='smooth':return z*z*(3-2*z)
      if family=='gamma':return z**exp
      return z
     lo=inv(v[:,:,:5].mean(-1,keepdim=True)); hi=inv(v[:,:,-5:].mean(-1,keepdim=True))
     off=torch.zeros((len(v),1,1),device='cuda',requires_grad=True)
     logw=torch.zeros_like(off,requires_grad=True)
     grid=torch.arange(-8,9,device='cuda').double()
     opt=torch.optim.Adam([off,logw],lr=.06)
     for _ in range(110):
      a=.5+.5*torch.erf((grid-off)/(1.414214*logw.exp()))
      pred=fw(lo+(hi-lo)*a)
      loss=(pred-v).square()[:,:,5:-5].mean()
      opt.zero_grad();loss.backward();opt.step()
     err=(pred-v).square()[:,:,5:-5].mean((1,2)).sqrt()*255
     return np.round([float(err.median()),float(err.mean()),*torch.quantile(logw.exp().detach().flatten(),torch.tensor([.1,.5,.9],device='cuda')).tolist()],3)
    for v in groups:
     print('rows',len(v))
     if len(v)==0:continue
     for fam,qs in [('linear',[1]),('logit',[.8,1.15,1.3,1.5,1.8,2.2]),('smooth',[1]),('gamma',[.6,.8,1.3,1.7,2.2])]:
      for q in qs:print(fam,q,fit(v,fam,q))


def color_lines():
    import numpy as np
    import torch
    import resolve as R
    import cv2
    from degrade import degrade
    cv2.setNumThreads(1)
    def line_samples(t):
        p=t.unfold(2,11,1).permute(1,2,0,3)
        l=p[:,:,:,:3].mean(-1); r=p[:,:,:,-3:].mean(-1)
        span=(r-l).abs()
        flat=torch.maximum(p[:,:,:,:3].std(-1),p[:,:,:,-3:].std(-1))
        mid=p[:,:,:,5]
        frac=((mid-l)*(r-l)).sum(-1)/(r-l).square().sum(-1).clamp_min(1e-8)
        # Exclude mostly single-channel lines, as these cannot identify a response.
        ok=(span.max(-1).values>.21)&(span.median(-1).values>.095)&(flat.amax(-1)<.025)&(frac>.1)&(frac<.9)
        a=l[ok]; b=r[ok]; m=mid[ok]
        return torch.stack([a,b,m],1)
    def pred(z,p,q):
        # inverse odds-power curve, followed by power to allow independent shadow emphasis
        a,b,m=z.unbind(1)
        def inv(x):
            x=x.clamp(1e-7,1-1e-7)
            return torch.sigmoid(torch.logit(x)/p)**(1/q)
        def fw(x):
            return torch.sigmoid(torch.logit(x.clamp(1e-7,1-1e-7)**q)*p)
        A,B=inv(a),inv(b)
        M=inv(m)
        w=B-A
        t=((M-A)*w).sum(1,keepdim=True)/w.square().sum(1,keepdim=True).clamp_min(1e-9)
        t=t.clamp(0.,1.)
        for _ in range(4):
            f=fw(A+t*w)
            J=(fw(A+(t+.0001)*w)-fw(A+(t-.0001)*w))/.0002
            t=(t+((m-f)*J).sum(1,keepdim=True)/J.square().sum(1,keepdim=True).clamp_min(.0001)).clamp(0,1)
        err=(fw(A+t*w)-m).square().sum(-1).sqrt()*255
        return err
    def test(name,imgs):
        vv=[]
        for im in imgs:
            x=R.to_t(im)
            vv.extend([line_samples(x),line_samples(x.transpose(1,2))])
        v=torch.cat(vv)
        for label,s in [('all',v),('opp',v[((v[:,0]-v[:,1]).amax(-1)>.08)&((v[:,0]-v[:,1]).amin(-1)<-.08)]),('same',v[((v[:,0]-v[:,1]).amin(-1)>0)|((v[:,0]-v[:,1]).amax(-1)<0)])]:
            if not len(s):continue
            results=[]
            for p in [.7,.85,1.,1.1,1.2,1.35,1.5,1.7,2.]:
                for q in [.75,1.,1.3]:
                    e=pred(s,p,q)
                    score=float(e.clamp_max(10).mean())
                    results.append((round(score,3),p,q))
            print(name,label,len(s),'best',sorted(results)[:5], 'q1',[v for v in results if v[2]==1],flush=True)
    test('target',R.targets())
    h=R.fit_hr(22)
    for name in ['blur','modeled','bic']:
        def obs(x):
            if name=='bic':return R.bicubic(x)
            if name=='modeled':return degrade(x)
            x=cv2.GaussianBlur(x.astype(np.float32),(15,15),2,borderType=cv2.BORDER_REFLECT)
            return cv2.resize(x,(x.shape[1]//4,x.shape[0]//4)).round().astype('uint8')
        test(name,[obs(a[:a.shape[0]//8*8,:a.shape[1]//8*8]) for a in h])


def sky_variance():
    import resolve as R
    import torch, numpy as np
    import torch.nn.functional as F
    x=R.to_t(R.targets()[0])[None]*255.
    # Project out local affine gradient, isolate fine and mid band noise, and estimate
    # neighbor covariance. Lag one avoids most independent final-rounding variance.
    hp=x-F.avg_pool2d(F.pad(x,(3,3,3,3),mode='reflect'),7,1)
    mask=(F.max_pool2d(x[:,:1],17,1,8)==0)[0,0]
    mask[:10]=False;mask[-10:]=False;mask[:,:10]=False;mask[:,-10:]=False
    avg=F.avg_pool2d(F.pad(x,(3,3,3,3),mode='reflect'),7,1)[0]
    out=[]
    for g in range(5,190,5):
        m=(avg[1]>=g-2.5)&(avg[1]<g+2.5)&mask
        if m.sum()<300:continue
        a=hp[0,1:,m]
        b=(hp.roll(1,2)+hp.roll(1,3)+hp.roll(-1,2)+hp.roll(-1,3))[0,1:,m]/4
        cov=a@b.T/a.shape[1]
        s=cov.diag().clamp_min(1e-8).sqrt()
        col=avg[1:,m].mean(1)/255
        out.append([*col.tolist(),*s.tolist(),float(cov[0,1]/s.prod())])
    v=np.array(out)
    print('G,B,lagSDg,lagSDb,corr')
    print(np.round(v*np.array([255,255,1,1,1]),3))
    def slope(u,method,prm):
        t=np.arange(1,10000)*.0001
        if method=='smooth':f=t+prm*t*(1-t)*(2*t-1)
        elif method=='odds':f=t**prm/(t**prm+(1-t)**prm)
        elif method=='gamma':f=t**prm
        elif method=='cos':f=t+prm*((1-np.cos(np.pi*t))/2-t)
        return np.interp(u,f,np.gradient(f,t))
    for method,values in [('smooth',np.arange(0,1.01,.1)),('cos',np.arange(0,1.01,.1)),('odds',np.arange(.8,2.51,.1)),('gamma',np.arange(.6,2.01,.1))]:
        res=[]
        for p in values:
            z=np.log(v[:,2:4]/slope(v[:,:2],method,p))
            ratio=z[:,0]-z[:,1]
            res.append((round(np.std(ratio),4),round(p,2),round(np.exp(ratio.mean()),2),round(np.std(z,axis=0).mean(),3)))
        print(method,'best',sorted(res)[:4])


def noise_controls():
    import torch, numpy as np, cv2
    import torch.nn.functional as F
    import resolve as R
    from degrade import degrade
    cv2.setNumThreads(1)
    def scatter(img):
        x=R.to_t(img)[None]*255
        hp=x-F.avg_pool2d(F.pad(x,(3,)*4,mode='reflect'),7,1)
        lp=F.avg_pool2d(x,16,16)[0]
        sig=(F.avg_pool2d(hp.square(),16,16)[0]).sqrt()
        n=F.avg_pool2d(hp*(hp.roll(1,2)+hp.roll(1,3)+hp.roll(-1,2)+hp.roll(-1,3))/4,16,16)[0]
        # Homogeneous, colored patches away from clipped endpoints. Fit within image.
        samples=[]
        for a,b in [(1,2),(0,1),(0,2)]:
            valid=(sig[a]<2.5)&(sig[b]<2.5)&(n[a]>.025)&(n[b]>.025)&(lp[a]>4)&(lp[b]>4)&(lp[a]<251)&(lp[b]<251)&((lp[a]-lp[b]).abs()>24)
            if valid.sum()>=12:
                samples.append((lp[[a,b]][:,valid].T.cpu().numpy()/255,n[[a,b]][:,valid].T.sqrt().log().diff(dim=1).flatten().cpu().numpy()))
        return samples
    def estimate(groups):
        qs=np.arange(.8,2.61,.05)
        results=[]
        for q in qs:
            sc=[]
            for m,z in groups:
                inv=m**(1/q)/(m**(1/q)+(1-m)**(1/q))
                d=np.log(q*m*(1-m)/(inv*(1-inv)))
                e=z-(d[:,1]-d[:,0])
                sc.append(np.mean(np.minimum((e-np.median(e))**2,1.0)))
            results.append(np.mean(sc) if sc else 99)
        return round(qs[np.argmin(results)],2),round(min(results),3),sum(len(v) for _,v in groups)
    for name in ['untreated','model']:
        groups=[]
        for i,h in enumerate(R.fit_hr(40)):
            h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
            if name=='untreated':
                x=cv2.GaussianBlur(h.astype(np.float32),(15,15),2.1,borderType=cv2.BORDER_REFLECT)
                im=cv2.resize(x,(x.shape[1]//4,x.shape[0]//4)).round().astype(np.uint8)
            else:im=degrade(h)
            g=scatter(im)
            if g:
                groups.extend(g)
                print(name,i,estimate(g))
        print(name,'combined',estimate(groups),flush=True)
    print('target',estimate(scatter(R.targets()[0])))


def width_calibration():
    import resolve as R
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import numpy as np
    torch.manual_seed(63)
    rng=np.random.RandomState(63)
    torch.set_grad_enabled(True)
    torch.backends.cudnn.allow_tf32=True
    imgs=[torch.from_numpy(np.ascontiguousarray(h)).cuda().permute(2,0,1) for h in R.fit_hr(40)]
    B,P=32,48
    def crops(indices):
        out=[]
        for i in rng.choice(indices,B):
            a=imgs[i]; y=rng.randint(a.shape[1]-4*P+1);x=rng.randint(a.shape[2]-4*P+1)
            t=a[:,y:y+4*P,x:x+4*P]
            if rng.rand()<.5:t=t.transpose(1,2)
            out.append(t)
        return torch.stack(out).float()/255.
    def uniform(low,high):
        return torch.empty((B,1,1,1),device='cuda').uniform_(low,high)
    def odds(x,q):
        x=x.clamp(0,1)
        a=x**q;b=(1-x)**q
        return a/(a+b)
    def simulate(indices,params=None):
        x=crops(indices)
        # Nuisance illumination and channel gains before the imaging operator.
        exp=uniform(.7,1.4)
        gain=torch.empty((B,3,1,1),device='cuda').uniform_(.77,1.23)
        x=(x**exp*gain).clamp(0,1)
        if params is None:
            sigma=uniform(.8,3.4);post=uniform(.85,2.25);net=uniform(.85,2.25)
        else:
            sigma,post,net=[uniform(float(p),float(p)) for p in params]
        x=odds(x,net/post)
        k=torch.arange(-9.5,10.,1.,device='cuda')
        weight=(-.5*(k/sigma.flatten()[:,None])**2).exp()
        weight=weight/weight.sum(1,keepdim=True)
        ww=(weight[:,:,None]*weight[:,None,:])[:,None].repeat_interleave(3,0)
        z=F.conv2d(F.pad(x,(8,8,8,8),mode='reflect').reshape(1,3*B,4*P+16,4*P+16),ww,stride=4,groups=3*B).reshape(B,3,P,P)
        return (odds(z,post)*255).round()/255, torch.stack([sigma.flatten(),post.flatten(),net.flatten()],1)
    def features(x):
        local=F.avg_pool2d(F.pad(x,(2,)*4,mode='reflect'),5,1)
        fine=x-local
        scale=F.avg_pool2d(F.pad(fine.square(),(3,)*4,mode='reflect'),7,1).add(2.e-5).sqrt()
        return torch.cat([x-.5,fine/scale,torch.log(scale*64)],1)[:,:,3:-3,3:-3]
    layers=[]
    for ci,co,st in [(9,48,1),(48,48,1),(48,64,2),(64,64,1),(64,80,2),(80,80,1),(80,96,2),(96,96,1)]:
        layers.extend([nn.Conv2d(ci,co,3,st,1),nn.GroupNorm(8,co),nn.SiLU()])
    net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(96,3)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    for it in range(2400):
        with torch.no_grad():x,lab=simulate(np.arange(36))
        pred=net(features(x))
        loss=(pred-lab).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if it in [1500,2050]:
            for g in opt.param_groups:g['lr']*=.35
        if it%500==499: print(it+1,'train RMSE', (pred-lab).square().mean(0).sqrt().detach().cpu().numpy().round(2),flush=True)
    with torch.no_grad():
        for actual in [(1.5,1.,1.),(2.1,1.,1.),(2.1,1.65,1.),(2.1,1.65,1.65),(2.6,1.9,1.9)]:
            pv=[]
            for _ in range(12):
                x,_=simulate(np.arange(36,40),actual)
                pv.extend(net(features(x)).cpu().numpy())
            print('known',actual,'prediction quantiles',np.percentile(pv,[25,50,75],axis=0).round(2).tolist(),flush=True)
        a=R.to_t(R.targets()[0])
        groups=[[],[],[]]
        for y in range(0,a.shape[1]-P+1,12):
            for x in range(0,a.shape[2]-P+1,12):
                s=a[:,y:y+P,x:x+P]
                grad=float((s[:,:,1:]-s[:,:,:-1]).abs().mean()*255)
                groups[0 if grad<2 else 1 if grad<10 else 2].append(s)
        for g in groups:
            if g:
                pv=torch.cat([net(features(t)) for t in torch.stack(g).split(32)]).cpu().numpy()
                print('target',len(g),np.percentile(pv,[10,25,50,75,90],axis=0).round(2).tolist())


def sensitivity():
    import cv2,numpy as np,torch
    import resolve as R
    from degrade import degrade
    cv2.setNumThreads(1)
    base=R.load()
    net=R.load()
    net.load_state_dict(torch.load('submission/edited.pt',weights_only=True,map_location='cpu'))
    def simulate(h,sig,p):
        u=h.astype(np.float32)/255.
        u=cv2.GaussianBlur(u,(19,19),sig,borderType=cv2.BORDER_REFLECT)
        u=cv2.resize(u,(u.shape[1]//4,u.shape[0]//4)).clip(0,1)
        a=u**p
        return np.ascontiguousarray(np.rint(255*a/(a+(1-u)**p)).astype('uint8'))
    for sig,p in [(1.6,1.65),(2.1,1.),(2.1,1.35),(2.1,1.65),(2.1,1.95),(2.7,1.65)]:
        scores=[]
        for h in R.fit_hr()[40:]:
            vals=[]
            for fy,fx in [(.28,.26),(.69,.73)]:
                y=4*int((h.shape[0]//4-112)*fy);x=4*int((h.shape[1]//4-112)*fx)
                high=h[y:y+448,x:x+448]
                lr=R.to_t(simulate(high,sig,p))[None]
                gt=R.to_t(high)
                vals.append([R.psnr_y(n(lr)[0],gt,border=20) for n in [base,net]])
            scores.append(np.mean(vals,axis=0))
        v=np.array(scores)
        print('sigma,p',sig,p,'base/edit',v.mean(0).round(3),'mean gain',round((v[:,1]-v[:,0]).mean(),3),flush=True)


def ordinary_stress():
    import numpy as np
    import cv2, torch
    import resolve as R
    cv2.setNumThreads(1)
    ref=R.load()
    net=R.load()
    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    def check(h):
        x=R.to_t(R.bicubic(h))[None];y=R.to_t(h)
        return np.array([R.psnr_y(n(x)[0],y) for n in (ref,net)])
    all_scores=[[],[],[]]
    for i,h in enumerate(R.fit_hr()[40:]):
        cy,cx=np.array(h.shape[:2])//2
        a=np.ascontiguousarray(h[cy-256:cy+256,cx-256:cx+256])
        soft=cv2.resize(cv2.resize(a,(48,48),interpolation=cv2.INTER_AREA),(512,512),interpolation=cv2.INTER_CUBIC)
        ink=(cv2.GaussianBlur(a,(0,0),3)//32*32).astype(np.uint8)
        for res,s in zip(all_scores,(a,soft,ink)):res.append(check(s))
    for name,v in zip(['photo crops','smooth','posterized'],all_scores):
        v=np.array(v)
        print(name,'mean',v.mean(0).round(3),'single deltas',(v[:,1]-v[:,0]).round(2))


if __name__=='__main__':
    cv2.setNumThreads(1)
    for check in [profile_target,edge_widths,color_lines,sky_variance,noise_controls,width_calibration,sensitivity,ordinary_stress]:
        torch.set_grad_enabled(False)
        check()

