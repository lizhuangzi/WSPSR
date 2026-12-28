import os,sys
from pathlib import Path
work=Path('work').resolve()
sys.path.insert(0,str(work))
(work/'adapt.py').write_text("import os\nimport time\nimport numpy as np\nimport torch\nimport resolve as R\nfrom degrade import degrade\n\ndef device_image(im):\n    return torch.from_numpy(np.ascontiguousarray(im)).to('cuda').permute(2,0,1)\n\ndef pairs():\n    train, val = [], []\n    for i,hr in enumerate(R.fit_hr()):\n        hr=np.ascontiguousarray(hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8])\n        item=tuple(device_image(im) for im in (hr,degrade(hr),R.bicubic(hr)))\n        (val if i%5==4 else train).append(item)\n    return train,val\n\ndef holdout(net, data):\n    results = []\n    for hr, src, bic in data:\n        err = [[], []]\n        for cy,cx in [(0.27,0.32),(0.53,0.72),(0.78,0.41)]:\n            ph, pw = min(96,src.shape[1]), min(96,src.shape[2])\n            y,x = round((src.shape[1]-ph)*cy),round((src.shape[2]-pw)*cx)\n            X = torch.stack([im[:,y:y+ph,x:x+pw] for im in (src,bic)]).float()/255\n            truth = hr[:,4*y:4*(y+ph),4*x:4*(x+pw)].float()/255\n            with torch.autocast('cuda',enabled=False):\n                outs=net(X.contiguous(memory_format=torch.channels_last)).float()\n            for j in range(2):\n                score=R.psnr_y(outs[j],truth,border=12)\n                err[j].append(10**(-score/10))\n        results.append(-10*np.log10(np.mean(err,axis=1)))\n    return np.array(results)\n\ndef batch(train, rng, patch, batch_size, ordinary_fraction):\n    xs,ys=[],[]\n    for b in range(batch_size):\n        hr,src,bic=train[rng.randint(len(train))]\n        im=bic if rng.rand()<ordinary_fraction else src\n        y=rng.randint(im.shape[1]-patch+1)\n        x=rng.randint(im.shape[2]-patch+1)\n        low=im[:,y:y+patch,x:x+patch]\n        high=hr[:,4*y:4*(y+patch),4*x:4*(x+patch)]\n        if rng.rand()<.5: low,high=low.flip((1,)),high.flip((1,))\n        if rng.rand()<.5: low,high=low.flip((2,)),high.flip((2,))\n        if rng.rand()<.5: low,high=low.transpose(1,2),high.transpose(1,2)\n        xs.append(low)\n        ys.append(high)\n    return [torch.stack(a).to(dtype=torch.float32,memory_format=torch.channels_last).div_(255) for a in (xs,ys)]\n\nCHECKS={40,200,500,900,1500,2200,3000}\nLIMIT=-.65\nCONFIGS=[(1500,1.6e-4,.28,40,10),(4400,1.3e-4,.30,48,10)]\ndef fit(net,train,val,base,stage,config,best):\n    steps,peak,fraction,patch,bs=config\n    rng=np.random.RandomState(1541+stage)\n    params=list(net.parameters())\n    for p in params: p.requires_grad_(True)\n    avg=[p.detach().clone() for p in params]\n    opt=torch.optim.Adam(params,lr=peak,fused=True)\n    luma=torch.tensor([.299,.587,.114],device='cuda').view(1,3,1,1)\n    t0=time.time()\n    for step in range(1,steps+1):\n        phase=(step-1)/steps\n        opt.param_groups[0]['lr']=peak*min(1,step/32)*(.08+.92*(.5+.5*np.cos(np.pi*phase)))\n        X,Y=batch(train,rng,patch,bs,fraction)\n        opt.zero_grad(set_to_none=True)\n        with torch.enable_grad(),torch.autocast('cuda',dtype=torch.bfloat16):\n            pred=net(X).float()\n            d=(pred-Y)[:,:,8:-8,8:-8]\n            dy=(d*luma).sum(1)\n            rms=(dy.square().mean((1,2))+1e-5).sqrt()\n            loss=.55*rms.mean()+.45*d.abs().mean()\n        loss.backward()\n        torch.nn.utils.clip_grad_norm_(params,1.)\n        opt.step()\n        if step%5==0:\n            torch._foreach_lerp_(avg,params,min(1.,max(.06,5/step)))\n        if step%100==0: print('step',step,'sec',round(time.time()-t0,1),flush=True)\n        if step in CHECKS or step==steps:\n            for p,a in zip(params,avg): p.data,a.data=a.data,p.data\n            scores=holdout(net,val)\n            delta=scores-base\n            m=delta.mean(0)\n            print('validation',stage,step,'delta',np.round(m,3),'each',np.round(delta.T,2).tolist(),flush=True)\n            if m[1]>=LIMIT and m[0]>best:\n                R.save(net,'submission/edited.pt')\n                best=float(m[0])\n                print('saved',best,flush=True)\n            for p,a in zip(params,avg): p.data,a.data=a.data,p.data\n    return best\n\ndef target_check(net):\n    before=R.load().to(memory_format=torch.channels_last)\n    rows=[]\n    for im in R.targets():\n        h,w=im.shape[:2]\n        ph,pw=min(h,128),min(w,128)\n        y,x=(h-ph)//2,(w-pw)//2\n        lr=im[y:y+ph,x:x+pw]\n        X=R.to_t(lr)[None].contiguous(memory_format=torch.channels_last)\n        def output(m):\n            return R.to_img(m(X)[0].float().clamp(0,1))\n        orig,edited=output(before),output(net)\n        def yerr(a,b):\n            v=(R.to_t(a)-R.to_t(b))*255\n            return (.299*v[0]+.587*v[1]+.114*v[2])[4:-4,4:-4]\n        row=[]\n        for hr in (orig,edited):\n            err=yerr(degrade(hr),lr)\n            row.extend([float(err.mean()),float(err.square().mean().sqrt())])\n        change=yerr(edited,orig)\n        row.extend([float(change.mean()),float(change.square().mean().sqrt())])\n        rows.append(row)\n    print('target mean [old bias, old rms, new bias, new rms, shift, change rms]',np.mean(rows,axis=0).round(3),flush=True)\n    print('target old/new rms per image',np.array(rows)[:,[1,3]].round(2).tolist(),flush=True)\n\ndef main(stage=0):\n    torch.set_num_threads(1)\n    torch.manual_seed(733)\n    net=R.load().to(memory_format=torch.channels_last)\n    train,val=pairs()\n    base=holdout(net,val)\n    print('base PSNR',base.mean(0).round(3),'stage',stage,flush=True)\n    best=-1e6\n    if stage:\n        net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))\n        best=(holdout(net,val)-base).mean(0)[0]\n    best=fit(net,train,val,base,stage,CONFIGS[stage],best)\n    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))\n    target_check(net)\n\nif __name__=='__main__':\n    import sys\n    for s in ([int(sys.argv[1])] if len(sys.argv)>1 else range(len(CONFIGS))):\n        main(s)\n")
import torch,numpy as np,resolve as R
import torch.nn.functional as F
from degrade import degrade
def shifts(imgs):
    stats=[]
    for im in imgs:
        x=R.to_t(im)
        h,w=x.shape[1:]
        win=torch.hann_window(h,device='cuda')[:,None]*torch.hann_window(w,device='cuda')[None]
        ft=torch.fft.fft2((x-x.mean((1,2),keepdim=True))*win)
        fy=torch.fft.fftfreq(h,device='cuda')[:,None]
        fx=torch.fft.fftfreq(w,device='cuda')[None]
        r=(fx**2+fy**2).sqrt()
        band=(r>.15)&(r<.38)
        row=[]
        for j in [0,2]:
            c=ft[j]*ft[1].conj()
            for m,f in [(band&(fx>0)&(fx>3*fy.abs()),fx),(band&(fy>0)&(fy>3*fx.abs()),fy)]:
                cross=c[m]/(c[m].abs()+1e-10)
                row.append(float(cross.mean().angle()/(-2*np.pi*f.expand_as(r)[m].mean())))
            for lo,hi in [(.1,.17),(.32,.44)]:
                m=(r>lo)&(r<hi)
                row.append(float((ft[j][m].abs().square().mean()/ft[1][m].abs().square().mean()).log10()))
        stats.append(row)
    print('channel shift & power',np.median(stats,0).round(3),'std',np.std(stats,0).round(3))

def border_stat(imgs):
    out=[]
    for im in imgs:
        x=R.to_t(im)
        y=x[0]*.299+x[1]*.587+x[2]*.114
        rows=[]
        for z in [y,y.flip((0,)),y.T,y.T.flip((0,))]:
            z=z[:17,8:-8]
            d=(z[1:]-z[:-1]).abs()
            rows.append((d.mean(1)/(d[2:12].mean()+1e-9)).cpu().numpy())
        out.append(rows)
    a=np.array(out)
    print('border normal first diffs',np.median(a,axis=(0,1))[:5].round(2),'by side',np.median(a[:,:,0],axis=0).round(2))

def feasibility(ims):
    LR=[]
    for im in ims:
        x=R.to_t(im)
        candidates=[]
        for cy,cx in [(.5,.5),(.25,.25),(.25,.75),(.75,.25),(.75,.75)]:
            a,b=int((x.shape[1]-72)*cy),int((x.shape[2]-72)*cx)
            p=x[:,a:a+72,b:b+72]
            importance=((p[:,:,1:]-p[:,:,:-1]).abs()*((p[:,:,1:]<.08)|(p[:,:,1:]>.92))).mean()
            candidates.append((float(importance),p))
        LR.append(max(candidates,key=lambda r:r[0])[1])
    obs=torch.stack(LR).flatten(0,1)[:,None].contiguous(memory_format=torch.channels_last)
    import torch.nn.functional as F
    for sigma,gamma,offset in [(1.85,1,0),(1.85,1.4,0),(1.85,2.2,0),(1.85,.55,0),(1.85,1,12),(1.6,1,0),(1.3,1,0),(.8,1,0),(0,1,0),(2.15,1,0)]:
        q=torch.arange(-7.5,8.,device='cuda').abs()/4
        k=torch.where(q<=1,1.5*q**3-2.5*q**2+1,-.5*q**3+2.5*q**2-4*q+2)/4
        if sigma>0:
            a=torch.arange(-7,8,device='cuda')
            g=torch.exp(-.5*(a/sigma)**2)
            k=F.conv1d(k.view(1,1,-1), (g/g.sum()).view(1,1,-1),padding=14).flatten()
        K=(k[:,None]*k[None,:])[None,None].contiguous(memory_format=torch.channels_last)
        pad=(len(k)-4)//2
        truth=(obs.pow(1/gamma)+offset/255)/(1+2*offset/255)
        x=F.interpolate(truth,scale_factor=4,mode='nearest')
        z=x
        for i in range(65):
            err=F.conv2d(z,K,stride=4,padding=pad)-truth
            if offset:
                err=torch.where((obs==0)&(err<0) | (obs==1)&(err>0),0,err)
            g=F.conv_transpose2d(err,K,stride=4,padding=pad)
            new=(z-15*g).clamp(0,1)
            z=new+(i/(i+3))*(new-x)
            x=new
        out=((F.conv2d(x,K,stride=4,padding=pad)*(1+2*offset/255)-offset/255).clamp(0,1)).pow(gamma)
        diff=(out-obs)[:,:,6:-6,6:-6]*255
        v=diff.reshape(len(ims),-1).square().mean(1).sqrt()
        print('range',sigma,gamma,offset,'mean',round(float(v.mean()),3),'each',v.cpu().numpy().round(2).tolist(),flush=True)

t=R.targets()
h=[im[:im.shape[0]//8*8,:im.shape[1]//8*8] for i,im in enumerate(R.fit_hr()) if i%5!=4][:20]
import cv2
for n,ims in [('target',t),('pre',[degrade(a) for a in h]),('post',[cv2.GaussianBlur(R.bicubic(a),(5,5),.55) for a in h]),('bic',[R.bicubic(a) for a in h])]:
    print(n,flush=True)
    shifts(ims)
    border_stat(ims)
feasibility(t)

import adapt
adapt.main(1)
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
