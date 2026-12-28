import sys
from pathlib import Path
sys.path.insert(0,str(Path('work').resolve()))
import torch, numpy as np, cv2
import resolve as R
from degrade import degrade
from adapt import warmup_lr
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

torch.manual_seed(31)
h=[im[:im.shape[0]//8*8,:im.shape[1]//8*8] for i,im in enumerate(R.fit_hr()) if i%5!=4]
target=R.targets()
s=[degrade(a) for a in h]
fit(edges(s),'synthetic response')
def makek(s,kind):
    axis=torch.arange(-14.5,15.,device='cuda')
    if kind=='direct':
        a=(-.5*(axis/s)**2).exp()
        return a/a.sum()
    u=torch.arange(-7,8,device='cuda')
    g=(-.5*(u/s).square()).exp();g/=g.sum()
    r=(torch.arange(-7.5,8.,device='cuda')/4).abs()
    c=torch.where(r<=1,1.5*r**3-2.5*r**2+1,-.5*r**3+2.5*r**2-4*r+2); c/=c.sum()
    return F.conv1d(c.view(1,1,-1),g.view(1,1,-1),padding=14).flatten()
def synth(im,k):
    x=R.to_t(im)[None]
    x=F.conv2d(F.pad(x,(13,13,0,0),'reflect'),k.view(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3)
    x=F.conv2d(F.pad(x,(0,0,13,13),'reflect'),k.view(1,1,-1,1).expand(3,1,-1,1),stride=(4,1),groups=3)[0].clamp(0,1)
    return R.to_img(x*x*(3-2*x))
def interval_fit(ims,k):
    samples=[]
    for im in ims:
        x=R.to_t(im)
        pp=[]
        for cy,cx in [(.5,.5),(.25,.25),(.25,.75),(.75,.25),(.75,.75)]:
            a,b=int((x.shape[1]-80)*cy),int((x.shape[2]-80)*cx)
            p=x[:,a:a+80,b:b+80]
            importance=((p[:,:,1:]-p[:,:,:-1]).abs()*((p[:,:,1:]<.10)|(p[:,:,1:]>.90))).mean()
            pp.append((float(importance),p))
        samples.append(max(pp,key=lambda z:z[0])[1])
    obs=torch.stack(samples).flatten(0,1)[:,None].contiguous(memory_format=torch.channels_last)
    inv=lambda x: .5-torch.sin(torch.asin(1-2*x.clamp(0,1))/3)
    lo,hi=inv(obs-.5/255),inv(obs+.5/255)
    K=(k[:,None]*k[None,:])[None,None].contiguous(memory_format=torch.channels_last)
    x=F.interpolate((lo+hi)*.5,scale_factor=4,mode='nearest')
    z=x
    for i in range(120):
        d=F.conv2d(z,K,stride=4,padding=13)
        err=d-d.clamp(min=lo,max=hi)
        g=F.conv_transpose2d(err,K,stride=4,padding=13)
        new=(z-15*g).clamp(0,1)
        z=new+(i/(i+3))*(new-x);x=new
    d=F.conv2d(x,K,stride=4,padding=13)
    diff=(d-d.clamp(min=lo,max=hi))[:,:,6:-6,6:-6]*255
    err=diff.reshape(len(ims),-1).square().mean(1).sqrt()
    return np.round([float(err.mean()),float(err.max()),float(diff.abs().max())],3)
def bands(ims):
    p=R.profile(ims)
    return np.round([p['lum_spectrum_'+str(k)].mean() for k in range(1,7)],3)
print('OBS bands',bands(target),flush=True)
for kind,sig in [('cubic',1.85),('cubic',2.0),('direct',2.20),('direct',2.30),('direct',2.38),('direct',2.46)]:
    k=makek(sig,kind)
    src=[synth(im,k) for im in h]
    print('kernel',kind,sig,'bands',bands(src),'feasible target',interval_fit(target,k),'known gen',interval_fit(src[:16],k),flush=True)

