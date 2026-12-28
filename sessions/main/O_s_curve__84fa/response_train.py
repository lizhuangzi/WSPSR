import sys
from pathlib import Path
work=Path('work').resolve()
sys.path.insert(0,str(work))
(work/'degrade.py').write_text("import numpy as np\nimport torch\nimport torch.nn.functional as F\n\n\ndef degrade(hr):\n    # Integrate a Gaussian optical blur and the antialiased cubic resize into\n    # one separable sampling kernel, centred between the two middle HR pixels.\n    device = \"cuda\" if torch.cuda.is_available() else \"cpu\"\n    x = torch.as_tensor(np.ascontiguousarray(hr), device=device).permute(2, 0, 1)[None].float()\n    sigma = 1.85\n    u = torch.arange(-7, 8, device=device, dtype=torch.float32)\n    g = (-0.5 * (u/sigma).square()).exp()\n    g /= g.sum()\n    r = (torch.arange(-7.5, 8., device=device)/4).abs()\n    cubic = torch.where(r <= 1, 1.5*r**3-2.5*r**2+1, -.5*r**3+2.5*r**2-4*r+2)\n    cubic /= cubic.sum()\n    k = F.conv1d(cubic.view(1,1,-1), g.view(1,1,-1), padding=14).flatten()\n    pad = (k.numel()-4)//2\n    # Symmetric extension also handles inputs smaller than the filter.\n    def reflected(n):\n        idx = torch.arange(-pad,n+pad,device=device).remainder(2*n)\n        return torch.minimum(idx,2*n-1-idx)\n    x = F.conv2d(x.index_select(3,reflected(x.shape[3])),k.view(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3)\n    x = F.conv2d(x.index_select(2,reflected(x.shape[2])),k.view(1,1,-1,1).expand(3,1,-1,1),stride=(4,1),groups=3)\n    v = (x[0]/255).clamp(0,1)\n    encoded = v.square() * (3-2*v)\n    return (255*encoded).round().permute(1,2,0).byte().cpu().numpy()\n")
(work/'adapt.py').write_text("import os\nimport time\nimport numpy as np\nimport torch\nimport resolve as R\nfrom degrade import degrade\n\nimport torch.nn.functional as F\n\ndef warmup_lr(hr):\n    # Integrate a Gaussian optical blur and the antialiased cubic resize into\n    # one separable sampling kernel, centred between the two middle HR pixels.\n    device = \"cuda\" if torch.cuda.is_available() else \"cpu\"\n    x = torch.as_tensor(np.ascontiguousarray(hr), device=device).permute(2, 0, 1)[None].float()\n    sigma = 1.85\n    u = torch.arange(-7, 8, device=device, dtype=torch.float32)\n    g = (-0.5 * (u/sigma).square()).exp()\n    g /= g.sum()\n    r = (torch.arange(-7.5, 8., device=device)/4).abs()\n    cubic = torch.where(r <= 1, 1.5*r**3-2.5*r**2+1, -.5*r**3+2.5*r**2-4*r+2)\n    cubic /= cubic.sum()\n    k = F.conv1d(cubic.view(1,1,-1), g.view(1,1,-1), padding=14).flatten()\n    pad = (k.numel()-4)//2\n    # Symmetric extension also handles inputs smaller than the filter.\n    def reflected(n):\n        idx = torch.arange(-pad,n+pad,device=device).remainder(2*n)\n        return torch.minimum(idx,2*n-1-idx)\n    x = F.conv2d(x.index_select(3,reflected(x.shape[3])),k.view(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3)\n    x = F.conv2d(x.index_select(2,reflected(x.shape[2])),k.view(1,1,-1,1).expand(3,1,-1,1),stride=(4,1),groups=3)\n    return x[0].round().clamp(0,255).permute(1,2,0).byte().cpu().numpy()\n\n\ndef device_image(im):\n    return torch.from_numpy(np.ascontiguousarray(im)).to('cuda').permute(2,0,1)\n\ndef pairs(stage):\n    forward = warmup_lr if stage < 2 else degrade\n    train, val = [], []\n    for i,hr in enumerate(R.fit_hr()):\n        hr=np.ascontiguousarray(hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8])\n        item=tuple(device_image(im) for im in (hr,forward(hr),R.bicubic(hr)))\n        (val if i%5==4 else train).append(item)\n    return train,val\n\ndef holdout(net, data):\n    results = []\n    for hr, src, bic in data:\n        err = [[], []]\n        for cy,cx in [(0.27,0.32),(0.53,0.72),(0.78,0.41)]:\n            ph, pw = min(96,src.shape[1]), min(96,src.shape[2])\n            y,x = round((src.shape[1]-ph)*cy),round((src.shape[2]-pw)*cx)\n            X = torch.stack([im[:,y:y+ph,x:x+pw] for im in (src,bic)]).float()/255\n            truth = hr[:,4*y:4*(y+ph),4*x:4*(x+pw)].float()/255\n            with torch.autocast('cuda',enabled=False):\n                outs=net(X.contiguous(memory_format=torch.channels_last)).float()\n            for j in range(2):\n                score=R.psnr_y(outs[j],truth,border=12)\n                err[j].append(10**(-score/10))\n        results.append(-10*np.log10(np.mean(err,axis=1)))\n    return np.array(results)\n\ndef batch(train, rng, patch, batch_size, ordinary_fraction):\n    xs,ys=[],[]\n    for b in range(batch_size):\n        hr,src,bic=train[rng.randint(len(train))]\n        im=bic if rng.rand()<ordinary_fraction else src\n        y=rng.randint(im.shape[1]-patch+1)\n        x=rng.randint(im.shape[2]-patch+1)\n        low=im[:,y:y+patch,x:x+patch]\n        high=hr[:,4*y:4*(y+patch),4*x:4*(x+patch)]\n        if rng.rand()<.5: low,high=low.flip((1,)),high.flip((1,))\n        if rng.rand()<.5: low,high=low.flip((2,)),high.flip((2,))\n        if rng.rand()<.5: low,high=low.transpose(1,2),high.transpose(1,2)\n        xs.append(low)\n        ys.append(high)\n    return [torch.stack(a).to(dtype=torch.float32,memory_format=torch.channels_last).div_(255) for a in (xs,ys)]\n\nCHECKS={40,200,500,900,1500,2200,3000,3900,4700}\nLIMIT=-.65\nCONFIGS=[(1500,1.6e-4,.28,40,10),(4400,1.3e-4,.30,48,10),(3800,1.4e-4,.52,56,10)]\ndef fit(net,train,val,base,stage,config,best):\n    steps,peak,fraction,patch,bs=config\n    rng=np.random.RandomState(1541+stage)\n    params=list(net.parameters())\n    for p in params: p.requires_grad_(True)\n    avg=[p.detach().clone() for p in params]\n    start_params=[p.detach().clone() for p in params] if stage>=2 else []\n    opt=torch.optim.Adam(params,lr=peak,fused=True)\n    luma=torch.tensor([.299,.587,.114],device='cuda').view(1,3,1,1)\n    t0=time.time()\n    for step in range(1,steps+1):\n        phase=(step-1)/steps\n        opt.param_groups[0]['lr']=peak*min(1,step/32)*(.08+.92*(.5+.5*np.cos(np.pi*phase)))\n        X,Y=batch(train,rng,patch,bs,fraction)\n        opt.zero_grad(set_to_none=True)\n        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.bfloat16):\n            pred=net(X).float()\n            d=(pred-Y)[:,:,8:-8,8:-8]\n            dy=(d*luma).sum(1)\n            rms=(dy.square().mean((1,2))+1e-5).sqrt()\n            loss=.55*rms.mean()+.45*d.abs().mean()\n        loss.backward()\n        torch.nn.utils.clip_grad_norm_(params,1.)\n        opt.step()\n        if step%5==0:\n            torch._foreach_lerp_(avg,params,min(1.,max(.06,5/step)))\n        if step%100==0: print('step',step,'sec',round(time.time()-t0,1),flush=True)\n        if step in CHECKS or step==steps:\n            for p,a in zip(params,avg): p.data,a.data=a.data,p.data\n            scores=holdout(net,val)\n            delta=scores-base\n            m=delta.mean(0)\n            print('validation',stage,step,'delta',np.round(m,3),'each',np.round(delta.T,2).tolist(),flush=True)\n            if m[1]>=LIMIT and m[0]>best:\n                R.save(net,'submission/edited.pt')\n                best=float(m[0])\n                print('saved',best,flush=True)\n            if stage >= 2:\n                score=float(m[0])\n                # Small weight interpolations give an ordinary-input fallback\n                # while the domain-dependent tone adjustment is still learning.\n                if m[1]<LIMIT:\n                    ema_copy=[p.detach().clone() for p in params]\n                    for alpha in [.80,.55,.35]:\n                        for p,old,end in zip(params,start_params,ema_copy):\n                            torch.lerp(old,end,alpha,out=p)\n                        trial=holdout(net,val)-base\n                        gain,normal=trial.mean(0)\n                        print('interpolation',alpha,round(gain,3),round(normal,3),flush=True)\n                        if normal>=LIMIT and gain>best:\n                            best=float(gain)\n                            R.save(net,'submission/edited.pt')\n                            break\n                    for p,end in zip(params,ema_copy): p.copy_(end)\n                if step>=200:\n                    if m[1]<-.60: fraction=min(.80,fraction+.06)\n                    if m[1]>-.25: fraction=max(.28,fraction-.04)\n            for p,a in zip(params,avg): p.data,a.data=a.data,p.data\n    return best\n\ndef target_check(net):\n    before=R.load().to(memory_format=torch.channels_last)\n    rows=[]\n    for im in R.targets():\n        h,w=im.shape[:2]\n        ph,pw=min(h,128),min(w,128)\n        y,x=(h-ph)//2,(w-pw)//2\n        lr=im[y:y+ph,x:x+pw]\n        X=R.to_t(lr)[None].contiguous(memory_format=torch.channels_last)\n        def output(m):\n            return R.to_img(m(X)[0].float().clamp(0,1))\n        orig,edited=output(before),output(net)\n        def yerr(a,b):\n            v=(R.to_t(a)-R.to_t(b))*255\n            return (.299*v[0]+.587*v[1]+.114*v[2])[4:-4,4:-4]\n        row=[]\n        for hr in (orig,edited):\n            err=yerr(degrade(hr),lr)\n            row.extend([float(err.mean()),float(err.square().mean().sqrt())])\n        change=yerr(edited,orig)\n        row.extend([float(change.mean()),float(change.square().mean().sqrt())])\n        rows.append(row)\n    print('target mean [old bias, old rms, new bias, new rms, shift, change rms]',np.mean(rows,axis=0).round(3),flush=True)\n    print('target old/new rms per image',np.array(rows)[:,[1,3]].round(2).tolist(),flush=True)\n\ndef main(stage=0):\n    torch.set_num_threads(1)\n    torch.manual_seed(733)\n    net=R.load().to(memory_format=torch.channels_last)\n    train,val=pairs(stage)\n    base=holdout(net,val)\n    print('base PSNR',base.mean(0).round(3),'stage',stage,flush=True)\n    best=-1e6\n    if stage:\n        net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))\n        best=(holdout(net,val)-base).mean(0)[0]\n    best=fit(net,train,val,base,stage,CONFIGS[stage],best)\n    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))\n    target_check(net)\n\nif __name__=='__main__':\n    import sys\n    for s in ([int(sys.argv[1])] if len(sys.argv)>1 else range(len(CONFIGS))):\n        main(s)\n")
import adapt
import numpy as np, torch, resolve as R
from degrade import degrade
import shutil
shutil.copyfile('submission/edited.pt','work/blur_checkpoint.pt')
def mixing(ims):
    exps=np.array([.4,.5,.6,.7,.8,.9,1.,1.1,1.25,1.5,1.8,2.2,2.6])
    rows=[]
    for im in ims:
        x=R.to_t(im)
        L,M,U=[],[],[]
        for z in [x,x.transpose(1,2)]:
            v=[z[:,:,i:i+z.shape[2]-10] for i in range(11)]
            l=(v[0]+v[1]+v[2])/3
            u=(v[8]+v[9]+v[10])/3
            m=v[5]
            d=u-l
            dr=d.norm(dim=0)
            alpha=((m-l)*d).sum(0)/(dr**2+1e-9)
            # Require flat ends, contrasting channels, and an interior transition.
            flat=(v[2]-v[0]).norm(dim=0)+(v[8]-v[10]).norm(dim=0)
            sel=(dr>.32)&(d.abs().sort(dim=0).values[1]>.12)&(flat<.105*dr)&(alpha>.12)&(alpha<.88)
            chrom=((u-u.mean(0)).norm(dim=0)+(l-l.mean(0)).norm(dim=0))
            sel &= chrom>.12
            for dest,vv in zip([L,M,U],[l,m,u]):
                dest.append(vv[:,sel].T)
        l,m,u=[torch.cat(g,0) for g in [L,M,U]]
        if len(l)<16: continue
        errs=[]
        for q in exps:
            ll,mm,uu=l.pow(q),m.pow(q),u.pow(q)
            d=uu-ll
            a=(((mm-ll)*d).sum(1,keepdim=True)/(d.square().sum(1,keepdim=True)+1e-9)).clamp(0,1)
            est=(ll+a*d).clamp(0,1).pow(1/q)
            errs.append((est-m).square().mean(1).sqrt()*255)
        E=torch.stack(errs)
        # Same points for all curves. Exclude multicolour boundaries.
        E=E[:,E.min(0).values<3.]
        if E.shape[1]<12: continue
        v=E.mean(1).cpu().numpy()
        rows.append(v-v[6])
    a=np.array(rows)
    print('colour mixing q',exps,'mean excess abs code error',a.mean(0).round(3),'best per image',exps[a.argmin(1)],flush=True)

t=R.targets()
h=[x[:x.shape[0]//8*8,:x.shape[1]//8*8] for i,x in enumerate(R.fit_hr()) if i%5!=4]
src=[degrade(x) for x in h]
mixing(src)
R.compare(degrade,n=20)
def invsmooth(im):
    x=R.to_t(im)
    return R.to_img(.5-torch.sin(torch.asin(1-2*x)/3))
def profile(ims):
    p=R.profile(ims)
    ks=['lum_spectrum_1','lum_spectrum_2','lum_spectrum_3','lum_spectrum_4','lum_spectrum_5','lum_spectrum_6','value_low','value_high','fine_bright_vs_dark','fine_skew','chroma_spread']
    return np.round([np.mean(p[k]) for k in ks],3)
print('linearized target',profile([invsmooth(x) for x in t]),flush=True)
print('linearized synth',profile([invsmooth(x) for x in src]),flush=True)
print('linearized medians',np.mean([np.median(x) for x in map(invsmooth,t)]),np.mean([np.median(x) for x in map(invsmooth,src)]),flush=True)

adapt.main(2)
def tiled(net,im):
    x=R.to_t(im)[None]
    _,_,h,w=x.shape
    out=torch.empty((3,4*h,4*w),device='cuda')
    for y in range(0,h,192):
        for col in range(0,w,192):
            bottom,right=min(y+192,h),min(col+192,w)
            a,b=max(0,y-24),max(0,col-24)
            region=x[:,:,a:min(h,bottom+24),b:min(w,right+24)]
            block=net(region.contiguous(memory_format=torch.channels_last))[0]
            out[:,4*y:4*bottom,4*col:4*right]=block[:,4*(y-a):4*(bottom-a),4*(col-b):4*(right-b)]
    return out

def full_check(net):
    before=R.load().to(memory_format=torch.channels_last)
    rows=[]
    for i,hr in enumerate(R.fit_hr()):
        if i%5!=4: continue
        hr=np.ascontiguousarray(hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8])
        Y=R.to_t(hr)
        row=[]
        for lr in [degrade(hr),R.bicubic(hr)]:
            for m in [before,net]:
                row.append(R.psnr_y(tiled(m,lr),Y))
        rows.append(row)
        print('full',i,np.round(row,3),flush=True)
    scores=np.array(rows)
    print('full mean',scores.mean(0).round(3),'delta',np.mean(scores[:,1::2]-scores[:,::2],0).round(3),flush=True)

net=R.load().to(memory_format=torch.channels_last)
net.load_state_dict(torch.load('submission/edited.pt',weights_only=True))
full_check(net)
