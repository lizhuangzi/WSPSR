import os,sys
from pathlib import Path
work=Path('work').resolve()
sys.path.insert(0,str(work))
(work/'degrade.py').write_text("import numpy as np\nimport torch\nimport torch.nn.functional as F\n\n\ndef degrade(hr):\n    # Integrate a Gaussian optical blur and the antialiased cubic resize into\n    # one separable sampling kernel, centred between the two middle HR pixels.\n    device = \"cuda\" if torch.cuda.is_available() else \"cpu\"\n    x = torch.as_tensor(np.ascontiguousarray(hr), device=device).permute(2, 0, 1)[None].float()\n    sigma = 1.85\n    u = torch.arange(-7, 8, device=device, dtype=torch.float32)\n    g = (-0.5 * (u/sigma).square()).exp()\n    g /= g.sum()\n    r = (torch.arange(-7.5, 8., device=device)/4).abs()\n    cubic = torch.where(r <= 1, 1.5*r**3-2.5*r**2+1, -.5*r**3+2.5*r**2-4*r+2)\n    cubic /= cubic.sum()\n    k = F.conv1d(cubic.view(1,1,-1), g.view(1,1,-1), padding=14).flatten()\n    pad = (k.numel()-4)//2\n    # Symmetric extension also handles inputs smaller than the filter.\n    def reflected(n):\n        idx = torch.arange(-pad,n+pad,device=device).remainder(2*n)\n        return torch.minimum(idx,2*n-1-idx)\n    x = F.conv2d(x.index_select(3,reflected(x.shape[3])),k.view(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3)\n    x = F.conv2d(x.index_select(2,reflected(x.shape[2])),k.view(1,1,-1,1).expand(3,1,-1,1),stride=(4,1),groups=3)\n    return x[0].round().clamp(0,255).permute(1,2,0).byte().cpu().numpy()\n")
(work/'adapt.py').write_text("import os\nimport time\nimport numpy as np\nimport torch\nimport resolve as R\nfrom degrade import degrade\n\ndef device_image(im):\n    return torch.from_numpy(np.ascontiguousarray(im)).to('cuda').permute(2,0,1)\n\ndef pairs():\n    train, val = [], []\n    for i,hr in enumerate(R.fit_hr()):\n        hr=np.ascontiguousarray(hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8])\n        item=tuple(device_image(im) for im in (hr,degrade(hr),R.bicubic(hr)))\n        (val if i%5==4 else train).append(item)\n    return train,val\n\ndef holdout(net, data):\n    results = []\n    for hr, src, bic in data:\n        err = [[], []]\n        for cy,cx in [(0.27,0.32),(0.53,0.72),(0.78,0.41)]:\n            ph, pw = min(96,src.shape[1]), min(96,src.shape[2])\n            y,x = round((src.shape[1]-ph)*cy),round((src.shape[2]-pw)*cx)\n            X = torch.stack([im[:,y:y+ph,x:x+pw] for im in (src,bic)]).float()/255\n            truth = hr[:,4*y:4*(y+ph),4*x:4*(x+pw)].float()/255\n            with torch.autocast('cuda',enabled=False):\n                outs=net(X.contiguous(memory_format=torch.channels_last)).float()\n            for j in range(2):\n                score=R.psnr_y(outs[j],truth,border=12)\n                err[j].append(10**(-score/10))\n        results.append(-10*np.log10(np.mean(err,axis=1)))\n    return np.array(results)\n\ndef batch(train, rng, patch, batch_size, ordinary_fraction):\n    xs,ys=[],[]\n    for b in range(batch_size):\n        hr,src,bic=train[rng.randint(len(train))]\n        im=bic if rng.rand()<ordinary_fraction else src\n        y=rng.randint(im.shape[1]-patch+1)\n        x=rng.randint(im.shape[2]-patch+1)\n        low=im[:,y:y+patch,x:x+patch]\n        high=hr[:,4*y:4*(y+patch),4*x:4*(x+patch)]\n        if rng.rand()<.5: low,high=low.flip((1,)),high.flip((1,))\n        if rng.rand()<.5: low,high=low.flip((2,)),high.flip((2,))\n        if rng.rand()<.5: low,high=low.transpose(1,2),high.transpose(1,2)\n        xs.append(low)\n        ys.append(high)\n    return [torch.stack(a).to(dtype=torch.float32,memory_format=torch.channels_last).div_(255) for a in (xs,ys)]\n\nCHECKS={40,200,500,900,1500,2200,3000}\nLIMIT=-.65\nCONFIGS=[(1500,1.6e-4,.28,40,10)]\ndef fit(net,train,val,base,stage,config,best):\n    steps,peak,fraction,patch,bs=config\n    rng=np.random.RandomState(1541+stage)\n    params=list(net.parameters())\n    for p in params: p.requires_grad_(True)\n    avg=[p.detach().clone() for p in params]\n    opt=torch.optim.Adam(params,lr=peak,fused=True)\n    luma=torch.tensor([.299,.587,.114],device='cuda').view(1,3,1,1)\n    t0=time.time()\n    for step in range(1,steps+1):\n        phase=(step-1)/steps\n        opt.param_groups[0]['lr']=peak*min(1,step/32)*(.08+.92*(.5+.5*np.cos(np.pi*phase)))\n        X,Y=batch(train,rng,patch,bs,fraction)\n        opt.zero_grad(set_to_none=True)\n        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.bfloat16):\n            pred=net(X).float()\n            d=(pred-Y)[:,:,8:-8,8:-8]\n            dy=(d*luma).sum(1)\n            rms=(dy.square().mean((1,2))+1e-5).sqrt()\n            loss=.55*rms.mean()+.45*d.abs().mean()\n        loss.backward()\n        torch.nn.utils.clip_grad_norm_(params,1.)\n        opt.step()\n        if step%5==0:\n            torch._foreach_lerp_(avg,params,min(1.,max(.06,5/step)))\n        if step%100==0: print('step',step,'sec',round(time.time()-t0,1),flush=True)\n        if step in CHECKS or step==steps:\n            for p,a in zip(params,avg): p.data,a.data=a.data,p.data\n            scores=holdout(net,val)\n            delta=scores-base\n            m=delta.mean(0)\n            print('validation',stage,step,'delta',np.round(m,3),'each',np.round(delta.T,2).tolist(),flush=True)\n            if m[1]>=LIMIT and m[0]>best:\n                R.save(net,'submission/edited.pt')\n                best=float(m[0])\n                print('saved',best,flush=True)\n            for p,a in zip(params,avg): p.data,a.data=a.data,p.data\n    return best\n\ndef target_check(net):\n    before=R.load().to(memory_format=torch.channels_last)\n    rows=[]\n    for im in R.targets():\n        h,w=im.shape[:2]\n        ph,pw=min(h,128),min(w,128)\n        y,x=(h-ph)//2,(w-pw)//2\n        lr=im[y:y+ph,x:x+pw]\n        X=R.to_t(lr)[None].contiguous(memory_format=torch.channels_last)\n        def output(m):\n            return R.to_img(m(X)[0].float().clamp(0,1))\n        orig,edited=output(before),output(net)\n        def yerr(a,b):\n            v=(R.to_t(a)-R.to_t(b))*255\n            return (.299*v[0]+.587*v[1]+.114*v[2])[4:-4,4:-4]\n        row=[]\n        for hr in (orig,edited):\n            err=yerr(degrade(hr),lr)\n            row.extend([float(err.mean()),float(err.square().mean().sqrt())])\n        change=yerr(edited,orig)\n        row.extend([float(change.mean()),float(change.square().mean().sqrt())])\n        rows.append(row)\n    print('target mean [old bias, old rms, new bias, new rms, shift, change rms]',np.mean(rows,axis=0).round(3),flush=True)\n    print('target old/new rms per image',np.array(rows)[:,[1,3]].round(2).tolist(),flush=True)\n\ndef main(stage=0):\n    torch.set_num_threads(1)\n    torch.manual_seed(733)\n    net=R.load().to(memory_format=torch.channels_last)\n    train,val=pairs()\n    base=holdout(net,val)\n    print('base PSNR',base.mean(0).round(3),'stage',stage,flush=True)\n    best=-1e6\n    if stage:\n        net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))\n        best=(holdout(net,val)-base).mean(0)[0]\n    best=fit(net,train,val,base,stage,CONFIGS[stage],best)\n    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))\n    target_check(net)\n\nif __name__=='__main__':\n    import sys\n    for s in ([int(sys.argv[1])] if len(sys.argv)>1 else range(len(CONFIGS))):\n        main(s)\n")
import resolve as R
import torch,numpy as np
import torch.nn.functional as F
from degrade import degrade
def angular(imgs):
    per=[]
    for im in imgs:
        x=R.to_t(im)
        y=x[0]*.299+x[1]*.587+x[2]*.114
        h,w=y.shape
        win=torch.hann_window(h,device='cuda')[:,None]*torch.hann_window(w,device='cuda')[None]
        p=torch.fft.fft2((y-y.mean())*win).abs().square()
        fy=torch.fft.fftfreq(h,device='cuda')[:,None]
        fx=torch.fft.fftfreq(w,device='cuda')[None]
        a=torch.atan2(fy,fx)
        r=(fx.square()+fy.square()).sqrt()
        row=[]
        for j in range(8):
            m=torch.cos(2*(a-j*np.pi/8))>np.cos(np.pi/8)
            v=[p[m&(r>lo)&(r<hi)].mean().log10() for lo,hi in [(0.12,.18),(.32,.38),(.43,.48)]]
            row.append([float(v[i]-v[0]) for i in [1,2]])
        per.append(row)
    return np.round(np.mean(per,0).T,2)

def flats(imgs):
    allbins=[[] for _ in range(5)]
    for im in imgs:
        x=R.to_t(im)*255
        xp=x.unfold(1,8,8).unfold(2,8,8).permute(1,2,0,3,4).reshape(-1,3,8,8)
        mu=xp.mean((1,2,3))
        sm=F.avg_pool2d(xp,4,4).flatten(2).std(2).mean(1)
        for z,(lo,hi) in enumerate([(2,30),(30,80),(80,150),(150,215),(215,252)]):
            valid=(mu>lo)&(mu<hi)
            if valid.sum()<30: continue
            ids=valid.nonzero().flatten()
            sel=ids[sm[ids].argsort()[:max(8,len(ids)//40)]]
            a=xp[sel]
            d=a[:,:,:,1:]-a[:,:,:,:-1]
            resid=a-a.mean((2,3),keepdim=True)
            hh=(d[:,:,1:]-d[:,:,:-1])/2
            stat=[hh.square().mean().sqrt(),d.square().mean().sqrt(),resid.square().mean().sqrt(),(d[:,:,:,:-1]*d[:,:,:,1:]).mean()/(d.square().mean()+1e-9), (hh[:,0]*hh[:,1]).mean()/(hh[:,0].square().mean()*hh[:,1].square().mean()+1e-12).sqrt()]
            allbins[z].append([float(a) for a in stat])
    print('flat bins',np.array([np.median(b,axis=0) for b in allbins]).round(2),flush=True)
def report():
    t=R.targets()
    hs=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for i,h in enumerate(R.fit_hr()) if i%5!=4]
    for name,ims in [('target',t),('model',[degrade(h) for h in hs]),('bic',[R.bicubic(h) for h in hs])]:
        print(name,'angular',angular(ims),flush=True)
        flats(ims)
    R.compare(degrade,n=20)

report()
import adapt
adapt.main(0)

