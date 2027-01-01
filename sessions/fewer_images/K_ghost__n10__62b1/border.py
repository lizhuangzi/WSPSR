import resolve as R, numpy as np, torch
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=190)
def borders(img):
    a=R.to_t(img)
    rows=[]
    for x in [a,a.flip([-1]),a.transpose(1,2),a.transpose(1,2).flip([-1])]:
        d=x[:,:,1:]-x[:,:,:-1]
        # gather moments normal differences and cross relations
        def feats(i):
            h=d[:,4:-4,i]; n=d[:,4:-4,i+1]; t=(x[:,5:-3,i+1]-x[:,3:-5,i+1])*.5
            w=(.008+torch.mean(torch.abs(d[:,4:-4,i:i+4]),dim=(0,2))).reciprocal()
            h=h*w;n=n*w;t=t*w
            return torch.stack([h.abs().mean(),h.square().mean().sqrt(),(h*n).mean()/n.square().mean(),(h*t).mean()/(h.square().mean()*t.square().mean()).sqrt()])
        f=feats(0);g=torch.stack([feats(i) for i in range(2,10)]).mean(0)
        rows.append(torch.cat([f[:2]/g[:2],f[2:]-g[2:]]).cpu().numpy())
    return np.stack(rows)
if __name__=='__main__':
    tar=np.array([borders(im) for im in R.targets()]); print('target',tar.mean(0),'se',tar.std(0)/3,'first',tar[:,:,0])
    from scipy.ndimage import gaussian_filter
    hs=R.fit_hr(25)
    yy,xx=np.mgrid[-8:9,-8:9]
    dev='cuda'
    for kind,k in [('gauss30',np.exp(-.5*((xx*.866+yy*.5)**2/3**2+(xx*.5-yy*.866)**2/.65**2))),('gauss45',np.exp(-.5*((xx+yy)**2/18+(xx-yy)**2/.72))),('line',((abs(xx-yy)<=0)&(abs(xx)<=3))*1.),('double',((xx==yy)&(abs(xx)==2))*1.)]:
        ker=torch.tensor(k/k.sum(),device=dev).float()[None,None]
        feats=[[] for _ in range(4)]
        for h in hs:
            a=R.to_t(h)[:,:h.shape[0]//8*8,:h.shape[1]//8*8]
            a=F.conv2d(F.pad(a[:,None],[8]*4,mode='reflect'),ker)[:,0]
            for i in range(4):
                feats[i].append(borders(R.to_img(a[:,i::4,i::4])))
        for i,fs in enumerate(feats):
            print(kind,i,np.round(np.mean(fs,0),2).tolist())

