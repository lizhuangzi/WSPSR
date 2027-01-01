import numpy as np, torch, resolve as R, cv2
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=210)
def collect(img):
    x=R.to_t(img)
    y=(x[0]*.299+x[1]*.587+x[2]*.114)*255
    out=[]
    for v in (y,y.flip([1]),y.T,y.T.flip([1])):
        v=v.contiguous()[:,:13]
        # Energy of cross-boundary differences, regularized by shared local
        # energy in that strip. Compare first 2 to 6 interior positions.
        n=9
        w=v.unfold(0,n,n//2).permute(0,2,1)
        d=w[:,:,1:]-w[:,:,:-1]
        e=d.square().mean(1)
        var=e[:,2:9].mean(1)
        keep=var>3.
        r=(e+.5)/(var[:,None]+.5)
        rat=(r[:,0].log()-.5*(r[:,2:8].log().mean(1)+r[:,1:7].log().mean(1)))[keep].clamp(-3,3)
        # Normalized correlation and gain with the next position.
        norm=(e+.5).sqrt()
        corr=(d[:,:,1:]*d[:,:,:-1]).mean(1)/(norm[:,1:]*norm[:,:-1])
        diff=corr[:,0]-.5*(corr[:,2:7].mean(1)+corr[:,1:6].mean(1))
        # Average vertical/tangential gradient, predicting shifts along
        # approximately straight oblique edges from first few interior rows.
        du=.5*(v[2:]-v[:-2])
        dx=.5*(du[:,1:]+du[:,:-1])
        dy=(v[1:-1,1:]-v[1:-1,:-1])
        aa=dx.unfold(0,15,5);bb=dy.unfold(0,15,5)
        dot=(aa*bb).sum(2); na=(aa*aa).sum(2); nb=(bb*bb).sum(2)
        slope=dot/(na+1)
        co=dot/(na*nb+1).sqrt()
        val=(co[:,1:4].abs().amin(1)>.75)&(slope[:,1:4].abs().amin(1)>.13)&(slope[:,1:4].abs().amax(1)<3)&(slope[:,1:4].std(1)<.23*slope[:,1:4].abs().mean(1))&(na[:,0:4].amin(1)>22)
        ratio=(slope[:,0]/slope[:,1:4].mean(1))[val]
        out.append((float(rat.mean()),float(diff[keep].mean()),ratio[torch.isfinite(ratio)].clamp(-.1,2.).cpu().numpy()))
    return out
def report(ims):
    rows=[collect(im) for im in ims]
    a=np.nanmean([[q[:2] for q in row] for row in rows],0)
    b=[np.concatenate([row[i][2] for row in rows]) for i in range(4)]
    return np.c_[a,[np.median(t) if len(t) else 0 for t in b],[len(t) for t in b]]
tar=report(R.targets()); print('target lrtb',tar,flush=True)
hr=R.fit_hr(30)
# Four interior cut boundaries per generic photo avoid preferential
# measuring camera or source-image borders in this calibration.
rng=np.random.RandomState(61)
imgs=[]
for im in hr:
    imgs.append(im[:im.shape[0]//8*8,:im.shape[1]//8*8])
    for _ in range(2):
        side=min(880,min(im.shape[:2])//8*8)
        y=rng.randint(im.shape[0]-side+1);x=rng.randint(im.shape[1]-side+1)
        imgs.append(im[y:y+side,x:x+side])
def gen(im,offset,border):
    g=cv2.GaussianBlur(im,(0,0),2.36,borderType=border)
    if offset==1.5:return cv2.resize(g,None,fx=.25,fy=.25,interpolation=cv2.INTER_CUBIC)
    return g[offset::4,offset::4]
for border in [cv2.BORDER_REFLECT_101,cv2.BORDER_REPLICATE,cv2.BORDER_REFLECT]:
 for off in [0,1,1.5]:
    a=report([gen(im,off,border) for im in imgs]); print('mode,offset',border,off,'left, right, top, bottom',a[:,:3],flush=True)


