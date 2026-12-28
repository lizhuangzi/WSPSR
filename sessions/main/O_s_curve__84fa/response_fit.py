import sys
from pathlib import Path
sys.path.insert(0,str(Path('work').resolve()))
import numpy as np,torch
import resolve as R
from degrade import degrade
import torch.nn.functional as F
def edges(ims):
    allpix=[]
    for im in ims:
        x=R.to_t(im)
        rows=[]
        for z in [x,x.transpose(1,2)]:
            v=[z[:,:,i:i+z.shape[2]-10] for i in range(11)]
            l=(v[0]+v[1]+v[2])/3; u=(v[8]+v[9]+v[10])/3
            m=v[5]; d=u-l; dr=d.norm(dim=0)
            alpha=((m-l)*d).sum(0)/(dr**2+1e-9)
            flat=(v[2]-v[0]).norm(dim=0)+(v[8]-v[10]).norm(dim=0)
            sel=(dr>.24)&(d.abs().sort(dim=0).values[1]>.085)&(flat<.12*dr)&(alpha>.10)&(alpha<.90)
            chrom=((u-u.mean(0)).norm(dim=0)+(l-l.mean(0)).norm(dim=0))
            sel &= chrom>.09
            rows.append(torch.stack([a[:,sel].T for a in [l,m,u]],1))
        rows=torch.cat(rows,0)
        if len(rows)>18: allpix.append(rows)
    return allpix
def lerp(x,xx,yy):
    i=torch.searchsorted(xx,x.contiguous()).clamp(1,len(xx)-1)
    return yy[i-1]+(x-xx[i-1])*(yy[i]-yy[i-1])/(xx[i]-xx[i-1]).clamp_min(1e-8)
def fit(data,label):
    xx=torch.tensor([0,.012,.03,.06,.10,.15,.21,.28,.36,.45,.55,.64,.72,.79,.85,.90,.94,.97,1.],device='cuda')
    print(label,'n', [len(d) for d in data])
    for split in [0,1,2]:
        sel=[d for i,d in enumerate(data) if i%2==split or split==2]
        # Sample equally from scenes.
        d=torch.cat([a[torch.randint(len(a),(1800,),device='cuda')] for a in sel])
        l,m,u=d.unbind(1)
        P=torch.zeros(len(xx)-1,device='cuda',requires_grad=True)
        opt=torch.optim.Adam([P],lr=.018)
        for step in range(550):
            j=torch.randint(len(d),(3072,),device='cuda')
            with torch.enable_grad():
                slopes=P.exp()
                yy=torch.cat([xx[:1],((xx[1:]-xx[:-1])*slopes).cumsum(0)])
                yy=yy/yy[-1]
                ll,mm,uu=[lerp(a[j],xx,yy) for a in [l,m,u]]
                dd=uu-ll
                alpha=(((mm-ll)*dd).sum(1,keepdim=True)/(dd.square().sum(1,keepdim=True)+1e-8)).clamp(0,1)
                pred=lerp(ll+alpha*dd,yy,xx)
                err=(pred-m[j]).square().mean(1)*255**2
                # Cauchy loss downweights three-colour boundaries.
                loss=torch.log1p(err/1.6**2).mean()+.055*(P[1:]-P[:-1]).square().mean()+.004*(P-P.mean()).square().mean()
            opt.zero_grad();loss.backward();opt.step()
        print('inverse',label,split, 'input',np.round(xx.cpu().numpy()*255).astype(int),'output',np.round(yy.detach().cpu().numpy()*255,1),flush=True)
def fieldhist(ims):
    H=[]
    for im in ims:
        x=(R.to_t(im)*255).round()[None]
        sets=[]
        for size in [1,2,3,5]:
            h=F.max_pool2d(x,size,1)
            lo=-F.max_pool2d(-x,size,1)
            hist=h[h==lo].long().bincount(minlength=256).cpu().numpy()
            sets.append(np.log1p(hist))
        H.append(sets)
    # Scan for code lattice shared across flat regions, allowing an S curve.
    v=np.arange(256)/255
    bank=[]
    for t in np.arange(.1,1.011,.01):
        bank.append(('smooth',round(t,2),(1-t)*v+t*v*v*(3-2*v)))
    for t in np.arange(1.05,2.501,.01):
        bank.append(('logit',round(t,2),v**t/(v**t+(1-v)**t)))
        bank.append(('piece',round(t,2),np.where(v<.5,.5*(2*v)**t,1-.5*(2-2*v)**t)))
    for t in np.arange(.1,1.001,.01):
        bank.append(('cos',round(t,2),(1-t)*v+t*(1-np.cos(np.pi*v))*.5))
    for t in np.arange(.5,2.501,.005):
        if abs(t-1)>.01:bank.append(('power',round(t,3),v**t))
    for size,hs in enumerate(np.array(H).mean(0)):
        sm=np.convolve(np.pad(hs,4,mode='edge'),np.ones(9)/9,'valid')
        a=(hs-sm)/(sm+.1)**.5
        peaks=[]
        for typ,t,T in bank:
            hits=np.bincount(np.rint(T*255).astype(int),minlength=256)>0
            hits=hits[16:248]
            if hits.sum()>len(hits)-10: continue
            score=np.mean(a[16:248][hits])-np.mean(a[16:248][~hits])
            peaks.append((typ,t,round(float(score),3)))
        print('hist',size,sorted(peaks,key=lambda p:-p[2])[:8])
from pathlib import Path
torch.manual_seed(31)
t=R.targets()
fieldhist(t)
fit(edges(t),'real')
h=[im[:im.shape[0]//8*8,:im.shape[1]//8*8] for i,im in enumerate(R.fit_hr()) if i%5!=4]
b=[degrade(x) for x in h]
fit(edges(b),'linear')

