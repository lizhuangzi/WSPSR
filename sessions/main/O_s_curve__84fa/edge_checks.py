import sys
from pathlib import Path
sys.path.insert(0,str(Path('work').resolve()))
import cv2,numpy as np,torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade
from adapt import device_image,holdout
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

def flatfield(ims):
    for i,im in enumerate(ims):
        x=R.to_t(im)*255
        a=x.unfold(1,12,12).unfold(2,12,12).permute(1,2,0,3,4).reshape(-1,3,12,12)
        mean=a.mean((2,3))
        sel=(mean.min(1).values>3)&(mean.max(1).values<252)
        a=a[sel]
        if len(a)<10: continue
        d1=(a[:,:,:,1:]-a[:,:,:,:-1])
        hf=(d1[:,:,1:]-d1[:,:,:-1])/2
        # Selection uses the variation of block averages, apart from fine noise.
        smooth=F.avg_pool2d(a,4,4).flatten(2).std(2).mean(1)
        idx=smooth.argsort()[:max(8,len(a)//60)]
        a,d1,hf=a[idx],d1[idx],hf[idx]
        rms=lambda z: np.round(z.square().mean((0,2,3)).sqrt().cpu().numpy(),2)
        corr=lambda z1,z2: round(float((z1*z2).mean()/((z1.square().mean()*z2.square().mean()).sqrt()+1e-12)),2)
        print('flattest',i,'rgb',a.mean((0,2,3)).int().tolist(),'hf',rms(hf),'d1',rms(d1),'d1 corr',corr(d1[:,:,:,1:],d1[:,:,:,:-1]),'rg',corr(hf[:,0],hf[:,1]),flush=True)

def edge_moments(ims):
    summaries=[]
    for im in ims:
        z=R.to_t(im)
        allrows=[]
        for c in [z,z.transpose(1,2)]:
            # Coordinate aligned edges, stable across three adjacent scan lines.
            c=(c[:,:-2]+c[:,1:-1]+c[:,2:])/3
            v=c.unfold(-1,11,1)
            left=v[...,:3].mean(-1); right=v[...,-3:].mean(-1); du=right-left
            power=du.square().sum(0)
            alpha=((v-left[...,None])*du[...,None]).sum(0)/(power[...,None]+1e-9)
            rough=(alpha[...,:3].amax(-1)-alpha[...,:3].amin(-1))+(alpha[...,-3:].amax(-1)-alpha[...,-3:].amin(-1))
            center=alpha[...,5]
            select=(power>.10)&(rough<.055)&(center>.10)&(center<.90)
            response=alpha[...,2:9][select]
            if len(response)==0: continue
            d=response[:,1:]-response[:,:-1]
            d=d/d.sum(1,keepdim=True).clamp(min=.5)
            axis=torch.arange(6,device='cuda')-2.5
            mu=(axis*d).sum(1,keepdim=True)
            var=((axis-mu).square()*d).sum(1)
            high=d.max(1).values
            allrows.append(torch.stack((var,high),dim=1))
        if allrows:
            rows=torch.cat(allrows)
            if len(rows)>25:
                summaries.append(torch.quantile(rows,torch.tensor([.1,.25,.5,.75,.90],device='cuda'),dim=0).cpu().numpy())
    print('step quantiles variance and peak',np.median(summaries,0).T.round(3),flush=True)

def alternatives(net):
    import cv2
    before=R.load().to(memory_format=torch.channels_last)
    val=[[],[],[]]
    for i,hr in enumerate(R.fit_hr()):
        if i%5!=4: continue
        hr=np.ascontiguousarray(hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8])
        b=R.bicubic(hr)
        k=cv2.GaussianBlur(hr,(0,0),2.2)
        for bucket,x in zip(val,[cv2.GaussianBlur(b,(5,5),.55),cv2.resize(k,None,fx=.25,fy=.25,interpolation=cv2.INTER_LINEAR),degrade(hr)]):
            X=device_image(x)
            bucket.append((device_image(hr),X,X))
    for name,data in zip(['post blur .55','Gaussian sampler 2.2','fitted pipeline'],val):
        m=holdout(net,data)[:,0]
        o=holdout(before,data)[:,0]
        print('alternative',name,'mean',np.round([o.mean(),m.mean(),(m-o).mean()],3),flush=True)

t=R.targets()
h=[x[:x.shape[0]//8*8,:x.shape[1]//8*8] for i,x in enumerate(R.fit_hr()) if i%5!=4]
b=[R.bicubic(x) for x in h]
for name,d in [('target',t),('pre',[degrade(x) for x in h]),('post',[cv2.GaussianBlur(a,(5,5),.55) for a in b]),('direct',[cv2.resize(cv2.GaussianBlur(x,(0,0),2.15),None,fx=.25,fy=.25,interpolation=cv2.INTER_LINEAR) for x in h]),('ordinary',b)]:
    print(name,flush=True)
    mixing(d)
    edge_moments(d)
    if name in ['target','pre']: flatfield(d)
net=R.load().to(memory_format=torch.channels_last)
net.load_state_dict(torch.load('submission/edited.pt',weights_only=True))
alternatives(net)

