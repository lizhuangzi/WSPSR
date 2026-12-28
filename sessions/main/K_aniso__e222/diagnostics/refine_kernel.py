import numpy as np,torch
import torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=4,linewidth=140,suppress=True)
D='cuda'
def gray(a):
    return (R.to_t(a)*torch.tensor([.299,.587,.114],device=D)[:,None,None]).sum(0)
def core(a,n):
    h,w=a.shape
    return a[(h-n)//2:(h-n)//2+n,(w-n)//2:(w-n)//2+n]
def feats(x):
    n=len(x)
    p=x.unfold(1,64,32).unfold(2,64,32).reshape(n,-1,64,64)
    w=torch.hann_window(64,device=D)
    f=torch.fft.fft2((p-p.mean((-2,-1),keepdim=True))*w[None,:,None]*w[None,None,:])
    pp=f.abs().square()
    log=(pp+1e-8).log().mean(1)
    ceps=torch.fft.ifft2(log).real
    c=torch.stack([ceps[:,j,k] for j,k in [(0,1),(1,0),(1,1),(1,-1),(0,2),(2,0),(1,2),(1,-2),(2,1),(2,-1),(0,3),(3,0),(2,2),(2,-2)]],1)
    freq=torch.fft.fftfreq(64,device=D)
    yy,xx=torch.meshgrid(freq,freq,indexing='ij')
    r=(xx**2+yy**2).sqrt()
    avg=pp.mean(1)
    low=avg[:,(r>.025)&(r<.085)].mean(-1)
    a=torch.stack([(avg[:,(r>lo)&(r<hi)].mean(-1)/low).log10() for lo,hi in ((.14,.22),(.22,.30),(.30,.39),(.39,.49),(.52,.66))],1)
    return torch.cat([c,a],1)
def kernel(sx,sy,rho,form,center=0):
    t=torch.arange(16,device=D)-7.5-center
    y,x=torch.meshgrid(t,t,indexing='ij')
    u=((x/sx)**2+(y/sy)**2-2*rho*x*y/(sx*sy))/(1-rho*rho)
    k=(-.5*u.clamp_min(1e-9)**form).exp()
    return (k/k.sum())[None,None]
def fit():
    hs=R.fit_hr(36); ts=R.targets()
    X=torch.stack([core(gray(a),768) for a in hs])[:,None]
    X=F.pad(X,(6,6,6,6),mode='reflect')
    T=feats(torch.stack([core(gray(a),192) for a in ts]))
    scale=T.std(0).clamp_min(.018)
    wt=torch.tensor([1.6,1.6,1.6,1.6,1.,1.,.65,.65,.65,.65,.5,.5,.55,.55,.8,.8,1,1,1],device=D)
    cache={}
    def test(p):
        p=tuple(round(q,4) for q in p)
        if p in cache:return cache[p]
        v=F.conv2d(X,kernel(*p),stride=4)[:,0]
        v=feats((v*255).round()/255)
        delta=(v.mean(0)-T.mean(0))/scale
        loss=float(((1+delta.square()).sqrt().sub(1)*wt).mean())
        cache[p]=loss
        return loss
    for form in (.8,1,1.25):
        start=(1.8,1.4,.30,form)
        best=start
        for step in (1.,.5,.25):
            for rep in range(2):
                for idx,unit in enumerate([.19,.15,.12]):
                    candidates=[list(best) for q in (-1,0,1)]
                    for vec,q in zip(candidates,(-1,0,1)):vec[idx]+=q*unit*step
                    best=tuple(min(candidates,key=test))
        print("best per shape",best,test(best),flush=True)
    order=sorted(cache,key=cache.get)
    print("top kernel options",[(p,round(cache[p],5)) for p in order[:10]],flush=True)
    for p in [order[0],(1.8,1.4,0.,1.)]:
        feat=feats((F.conv2d(X,kernel(*p),stride=4)[:,0]*255).round()/255)
        print("target-model",p,np.round((T.mean(0)-feat.mean(0)).cpu().numpy(),4),flush=True)
    return order[0]

def border(im):
    z=gray(im) if not torch.is_tensor(im) else im
    d=[]
    for axis in (z,z.T):
        sides=[]
        for x in (axis,axis.flip([0])):
            # Normalize within short strips; use medians so a boundary object has limited influence.
            z0=x[:13].unfold(1,32,16).permute(1,0,2)
            measures=[]
            for u in (z0, z0[:,:,1:]-z0[:,:,:-1]):
                dif=(u[:,1:]-u[:,:-1]).square().mean(2)
                rat=((dif[:,0]+.00001)/(dif[:,2:8].mean(1)+.00001)).log()
                measures.append(float(rat.clamp(-2,2).mean()))
            sides.append(measures)
        d.extend(np.array(sides[0])-np.array(sides[1]))
    return d
def checkphase(p):
    t=np.array([border(x) for x in R.targets()])
    print('perimeter phase target mean/se',t.mean(0),t.std(0)/len(t)**.5)
    for off in [-1.5,0.,1.5]:
        rows=[]
        for a in R.fit_hr(32):
            x=gray(a)[None,None]
            l=F.conv2d(F.pad(x,(6,6,6,6),mode='reflect'),kernel(*p,center=off),stride=4)[0,0]
            rows.append(border((l*255).round()/255))
        print('phase option',off,np.mean(rows,0),np.std(rows,0)/len(rows)**.5)
def gamut(imgs,label):
    # Colors of locally constant single-channel patches with variation in another channel.
    hist=torch.zeros(3,256,device=D)
    for img in imgs:
        x=R.to_t(img)[None]*255
        hi=F.max_pool2d(x,5,2)
        lo=-F.max_pool2d(-x,5,2)
        spread=hi-lo
        for j in range(3):
            sel=((spread[:,j]<1.1)&(spread.amax(1)>10))
            c=((hi[:,j]+lo[:,j])*.5)[sel].round().long()
            hist[j]+=torch.bincount(c,minlength=256)
    print(label,'clipped channel modes',[(r.topk(12).indices.tolist(),r.topk(12).values.int().tolist()) for r in hist])
if __name__=='__main__':
    p=fit()
    checkphase(p)
    gamut(R.targets(),'target')
    gamut([R.bicubic(h) for h in R.fit_hr(32)],'bicubic')

