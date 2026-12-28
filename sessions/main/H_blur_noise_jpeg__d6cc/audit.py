"""Full-image audit on five reserved scenes and an unpaired cycle check on all targets."""
import cv2
import numpy as np
import torch
import resolve as R
from degrade import degrade

def predict(net,l):
    x=R.to_t(l)[None]
    try:
        return net(x.contiguous(memory_format=torch.channels_last))[0]
    except torch.cuda.OutOfMemoryError:
        pass
    torch.cuda.empty_cache()
    print('Using 20-pixel LR halo tiles for',l.shape,flush=True)
    c,h,w=x.shape[1:]
    sr=torch.empty((3,h*4,w*4),device='cuda')
    for y in range(0,h,152):
        for k in range(0,w,152):
            a,b=max(0,y-20),max(0,k-20)
            y1,x1=min(h,y+152),min(w,k+152)
            tile=x[:,:,a:min(h,y1+20),b:min(w,x1+20)]
            v=net(tile.contiguous(memory_format=torch.channels_last))[0]
            sr[:,4*y:4*y1,4*k:4*x1]=v[:,4*(y-a):4*(y1-a),4*(k-b):4*(x1-b)]
    return sr

def cycle_metric(net,ims,hrs=None):
    w=torch.tensor([.299,.587,.114],device='cuda')[:,None,None]
    cycle,edges,mean,quiet,strong=[],[],[],[],[]
    for i,l in enumerate(ims):
        # Keep block alignment and score only the interior.
        p=min(160, min(l.shape[:2])//16*16)
        y,x=((n-p)//32*16 for n in l.shape[:2])
        l=l[y:y+p,x:x+p]
        pred=predict(net,l) if hrs is None else R.to_t(hrs[i][4*y:4*(y+p),4*x:4*(x+p)])
        obs=R.to_t(l)
        re=R.to_t(degrade(R.to_img(pred)))
        diff=((obs-re)*w).sum(0)[8:-8,8:-8]
        cycle.append(float((diff.square().mean()+1e-14).log10()*-10))
        before=R.to_t(R.bicubic(R.to_img(pred)))
        yhi=(before*w).sum(0)[8:-8,8:-8]
        v=[]
        for axis in (0,1):
            dy=yhi.diff(dim=axis).abs().transpose(axis,1)
            a=torch.stack([dy[:,j::8].mean() for j in range(8)])
            v.append(float(a[-1]/a[:-1].mean()))
        edges.append(np.mean(v))
        # Use identical masks for both networks. The 5x5 average selects structural
        # edges while the within-block residual measures fine detail and noise.
        plane=(obs*w).sum(0)
        blocks=lambda z:z[8:-8,8:-8].unfold(0,8,8).unfold(1,8,8)
        sm=torch.nn.functional.avg_pool2d(plane[None,None],5,1,2)[0,0]
        score=blocks(sm).std((-2,-1))
        hp=lambda z:z-torch.nn.functional.avg_pool2d(z[None,None],3,1,1)[0,0]
        amp=blocks(hp((before*w).sum(0))).square().mean((-2,-1))
        quiet.append(float(amp[score<=torch.quantile(score,.2)].mean().sqrt()*255))
        strong.append(float(amp[score>=torch.quantile(score,.8)].mean().sqrt()*255))
        mean.append(float((((before-obs)*w).sum(0)[8:-8,8:-8]).mean().abs()*255))
    return np.array([cycle,edges,mean,quiet,strong])
def main():
    torch.backends.cudnn.allow_tf32=True
    base,net=[R.load().to(memory_format=torch.channels_last) for _ in range(2)]
    state=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(state,strict=True)
    images=R.fit_hr()[38:]
    rows=[]
    for i,h in enumerate(images):
        h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        vals=[]
        for l in (degrade(h),R.bicubic(h)):
            vals.extend(R.psnr_y(predict(m,l),R.to_t(h)) for m in [base,net])
        rows.append(vals)
        print('audit',38+i,np.round(vals,4),flush=True)
    print('full-image checkpoint-selection scenes',np.round(np.mean(rows[:7],axis=0),4))
    print('full-image reserved five',np.round(np.mean(rows[7:],axis=0),4))
    print('full-image all twelve',np.round(np.mean(rows,axis=0),4))
    a,b=[cycle_metric(m,R.targets()) for m in [base,net]]
    print('target re-degradation PSNR, grid ratio, abs mean bias, quiet/strong highpass RMS original',a.mean(1),'edited',b.mean(1))
    print('target cycle PSNR delta by image',(b[0]-a[0]).round(2))
    aligned=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in images]
    simulated=[degrade(h) for h in aligned]
    for label,m,oracle in [('original',base,None),('edited',net,None),('HR oracle',None,aligned)]:
        print('modeled grid/bias/quiet/strong',label,cycle_metric(m,simulated,oracle)[1:].mean(1),flush=True)
    # Assess PSF/noise uncertainty at the same three registered validation crops.
    from pathlib import Path
    from adapt import evaluation, make_data
    if Path('work/pilot.pt').exists():
        pilot=R.load().to(memory_format=torch.channels_last)
        pilot.load_state_dict(torch.load('work/pilot.pt',map_location='cpu',weights_only=True))
        val=make_data(images[:7],np.random.RandomState(11),1)
        for label,m in [('original',base),('jpeg-only pilot',pilot),('final',net)]:
            print('corrected simulation',label,evaluation(m,val).mean(0).round(4),flush=True)
        print('pilot target re-degradation/grid/bias/quiet/strong',cycle_metric(pilot,R.targets()).mean(1))
        del val,pilot
    for label,sx,sy,sig,shared in [('no extra blur',0,0,6.65,False),
                                    ('more blur',1.2,2.0,6.65,False),
                                    ('shared-channel noise',.7,1.3,4.45,True)]:
        rng=np.random.default_rng(724)
        data=[]
        for a in images[:7]:
            a=np.ascontiguousarray(a[:a.shape[0]//8*8,:a.shape[1]//8*8])
            ha=cv2.GaussianBlur(a,(0,0),sx,sigmaY=sy) if sy else a
            l=R.bicubic(ha)
            shape=(*l.shape[:2],1) if shared else l.shape
            l=np.clip(np.rint(l+rng.standard_normal(shape,dtype=np.float32)*sig),0,255).astype(np.uint8)
            l=cv2.imdecode(cv2.imencode('.jpg',l[...,::-1],[1,61])[1],1)[...,::-1].copy()
            data.append(tuple(torch.from_numpy(z).cuda().permute(2,0,1) for z in [a,l,l]))
        x=evaluation(base,data)[:,0]; y=evaluation(net,data)[:,0]
        print('sensitivity',label,'original',x.mean(),'edited',y.mean(),'change',(y-x).mean(),flush=True)

if __name__=='__main__':main()
