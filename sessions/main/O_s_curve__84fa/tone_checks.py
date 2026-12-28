import sys
from pathlib import Path
sys.path.insert(0,str(Path('work').resolve()))
import torch,numpy as np,resolve as R
import torch.nn.functional as F
from degrade import degrade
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

def flat_codes(ims):
    alls=[]
    for im in ims:
        x=(R.to_t(im)*255).round()[None]
        tab=[]
        for size in [1,3,5,9]:
            hi=F.max_pool2d(x,size,1)
            lo=-F.max_pool2d(-x,size,1)
            hist=hi[hi==lo].long().bincount(minlength=256)
            tab.append(hist.cpu().numpy())
        alls.append(tab)
    out=np.array(alls)
    for size in [1,2,3]:
        v=out[:,size]
        print('kernel index',size,'flat per-image', (v[:,160:253]>0).sum(1))
        print('code support per scene',(v[:,160:253]>0).sum(0))
        # Per-image capped counts, suppress smooth brightness distributions.
        for rep in ['log','presence']:
            h=np.log1p(v).sum(0) if rep=='log' else (v>0).sum(0).astype(float)
            sm=np.convolve(np.pad(h,4,mode='edge'),np.ones(9)/9,'valid')
            a=(h-sm)/(sm+2)**.65
            res=[]
            for g in np.arange(1.08,2.651,.002):
                T=np.rint((np.arange(256)/255)**g*255).astype(int)
                support=np.bincount(T,minlength=256)[80:254]>0
                z=a[80:254]
                res.append((round(g,3),round(float(np.mean(z[support])-np.mean(z[~support])),3)))
            # Separate modes
            top=[]
            for pair in sorted(res,key=lambda p:-p[1]):
                if all(abs(pair[0]-q[0])>.025 for q in top): top.append(pair)
                if len(top)==7: break
            print(rep,'gamma peaks',top,flush=True)
    print('large constant values')
    for i,row in enumerate(out[:,3]):
        ids=np.where((row>25)&(np.arange(256)>90)&(np.arange(256)<255))[0]
        if len(ids): print(i,ids.tolist())
def tone(x,g):
    return (x.clamp(0,1).pow(g)*255).round().clamp(0,255).byte()
def sim(h,g,inv=False,pre=False):
    device='cuda'
    x=R.to_t(h)[None]
    if inv: x=x.pow(1/g)
    if pre: x=x.pow(g)
    u=torch.arange(-7,8,device=device)
    gg=(-.5*(u/1.85)**2).exp(); gg/=gg.sum()
    r=(torch.arange(-7.5,8.,device=device)/4).abs()
    cc=torch.where(r<=1,1.5*r**3-2.5*r**2+1,-.5*r**3+2.5*r**2-4*r+2); cc/=cc.sum()
    k=F.conv1d(cc.view(1,1,-1),gg.view(1,1,-1),padding=14).flatten()
    y=F.conv2d(F.pad(x,(13,13,0,0),'reflect'),k.view(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3)
    y=F.conv2d(F.pad(y,(0,0,13,13),'reflect'),k.view(1,1,-1,1).expand(3,1,-1,1),stride=(4,1),groups=3)
    return tone(y[0],1 if pre else g).permute(1,2,0).cpu().numpy()
def desc(ims):
    p=R.profile(ims)
    ks=['value_low','value_high','chroma_spread','fine_skew','fine_bright_vs_dark','fine_kurtosis','lum_spectrum_3','lum_spectrum_6']
    q=[]
    for im in ims:
        x=R.to_t(im)*255
        y=x[0]*.299+x[1]*.587+x[2]*.114
        q.append(torch.quantile(y.flatten()[::11],torch.tensor([.005,.05,.25,.5,.75,.95,.995],device='cuda')).tolist())
    print('desc',np.round([np.mean(p[k]) for k in ks],3),'quantiles',np.mean(q,0).round(1),flush=True)
t=R.targets()
h=[im[:im.shape[0]//8*8,:im.shape[1]//8*8] for i,im in enumerate(R.fit_hr()) if i%5!=4]
print('TARGET',flush=True)
flat_codes(t)
desc(t)
for g,inv,pre in [(1,False,False),(1.35,False,False),(1.55,False,False),(1.8,False,False),(1.55,True,False),(1.55,False,True)]:
    print('model',g,inv,pre,flush=True)
    ims=[sim(x,g,inv,pre) for x in h]
    mixing(ims)
    desc(ims)
    if g==1.55 and not inv and not pre: flat_codes(ims)

