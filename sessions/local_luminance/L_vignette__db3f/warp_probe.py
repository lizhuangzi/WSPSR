import cv2
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=4,suppress=True)
def probe(ims,label):
    curves=[]; scanlines=[]
    ks=torch.arange(-.18,.1801,.002,device='cuda')
    freqs=torch.linspace(.002,.24,239,device='cuda')
    for i,im in enumerate(ims):
        c=R.to_t(im); z=(c*c.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
        h,w=z.shape
        yy,xx=torch.meshgrid(torch.arange(h,device='cuda')-(h-1)/2,torch.arange(w,device='cuda')-(w-1)/2,indexing='ij')
        s=(xx**2+yy**2)*4/(h*h+w*w)
        row=[]
        for j,(a,coord) in enumerate([(z,xx),(z.T,yy.T)]):
            def energy(v):
                return F.avg_pool2d(F.pad(v[None,None],(2,2,2,2),mode='reflect'),5,1)[0,0]
            hf=energy((a.roll(1,1)+a.roll(-1,1)-2*a).square())
            mf=energy((a.roll(2,1)-a.roll(-2,1)).square())
            feat=((hf+2e-6)/(mf+1e-5)).log()
            # remove spatially varying scene content / large-scale contrast
            lp=F.avg_pool2d(F.pad(feat[None,None],(12,12,12,12),mode='reflect'),25,1)[0,0]
            feat=(feat-lp)
            mask=(mf>.0001)&(coord.abs()>10)
            mask[:6]=False;mask[-6:]=False;mask[:,:6]=False;mask[:,-6:]=False
            feat=feat[mask][::4].clamp(-2,2)
            geom=coord*(s if j==0 else s.T)
            p=geom[mask][::4]
            waves=2*torch.pi*freqs[:,None]*p
            row.append((waves.cos()@feat/len(feat)).cpu().numpy())
        curves.append(row)
        # Long-line straightness statistic: Radon histogram of tangent-aligned edge pixels.
        u=(z*255).round().byte().cpu().numpy()
        ed=cv2.Canny(u,40,100,L2gradient=True)
        iy,ix=np.where(ed>0); ix=torch.from_numpy(ix).cuda();iy=torch.from_numpy(iy).cuda()
        px=xx[iy,ix];py=yy[iy,ix];pr=s[iy,ix]
        ang=torch.arange(180,device='cuda')*np.pi/180
        X=ang.cos()[:,None]*px + ang.sin()[:,None]*py
        def score(k):
            pos=X*(1+k*pr[None,:])
            bins=(pos+850).floor().long()
            wt=pos.floor()+1-pos
            H=pos.new_zeros((180,1704))
            H.scatter_add_(1,bins,wt);H.scatter_add_(1,bins+1,1-wt)
            excess=(H-F.avg_pool1d(H[:,None],15,1,7)[:,0]).clamp_min(0)
            return excess.topk(40,dim=1).values.pow(4).mean().log().item()
        scanlines.append([score(k) for k in ks])
    f=freqs.cpu().numpy()
    curves=np.array(curves)
    for ar in [curves.mean((0,1)),curves.mean(0)[0],curves.mean(0)[1]]:
        inds=ar.argsort()[-8:][::-1]; print(label,'phase scan',list(zip(np.round(f[inds],3),np.round(ar[inds],4))))
    k=ks.cpu().numpy(); scores=np.array(scanlines)
    print(label,'line peaks',np.round(k[scores.argmax(1)],3))
    print(label,'line mean top',k[(scores-scores.mean(1,keepdims=True)).mean(0).argsort()[-10:]])
    print(label,'score deltas',(scores-scores[:,90:91]).mean(0)[::5].round(3))
probe(R.targets(),'source')
probe([R.bicubic(h) for h in R.fit_hr(15)],'generic')
