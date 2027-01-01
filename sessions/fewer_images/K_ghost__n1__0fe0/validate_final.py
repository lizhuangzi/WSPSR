"""Independent spatial coverage, robustness, and unpaired edge checks."""
import numpy as np, torch, resolve as R
import torch.nn.functional as F
from scipy.special import ndtr
from scipy.optimize import least_squares
from degrade import degrade
np.set_printoptions(precision=3,suppress=True)
small=R.targets()[0][:8,:16]
test=degrade(small)
assert test.dtype==np.uint8 and test.shape==(2,4,3) and np.array_equal(test,degrade(small))
print('minimum-side and repeatability checks passed')
original = R.load().to(memory_format=torch.channels_last)
edited = R.load().to(memory_format=torch.channels_last)
sd=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
assert all(k in sd and sd[k].shape==q.shape and torch.isfinite(sd[k]).all() for k,q in original.state_dict().items())
edited.load_state_dict(sd,strict=True)
print('verified',len(sd),'state tensors and',sum(q.numel() for q in sd.values()),'values')
def sr(net,bits):
    a=net(R.to_t(bits)[None].contiguous(memory_format=torch.channels_last))[0]
    return a
def edge_alpha(a):
    # Fit the originally observed delay to a 2-step edge; leave position and primary width free.
    ds=[]
    for b,s in [(74.43,.078),(90.78,.073),(425.23,-.046),(441.23,-.052)]:
        r=np.arange(185,285); rr=r-235; center=s*rr+b
        ix=center.astype(int)[:,None]+np.arange(-5,7)
        obs=a[r[:,None],ix].astype(float)
        delay=-1.25+s*.75
        def resid(p):
            slope,bias,width,alpha=p
            v=ix-center[:,None]-rr[:,None]*slope-bias
            f=(1-alpha)*ndtr(v/width)+alpha*ndtr((v-delay)/width)
            X=np.stack((np.ones_like(f),f,v*(1-f),v*f),2)
            return (X@np.linalg.pinv(X)@obs-obs).ravel()
        opt=least_squares(resid,[0,0,.4,.25],bounds=([-.05,-3,.08,-.3],[.05,3,2,.7]),loss='soft_l1',f_scale=2.)
        ds.append(opt.x[-1])
    return np.round(ds,3)
a=R.targets()[0]
print('target input echo fractions',edge_alpha(a))
for name,n in [('original',original),('edited',edited)]:
    out=R.to_img(sr(n,a))
    obs=degrade(out)
    comp=R.bicubic(out)
    print(name,'target cycle Y',R.psnr_y(R.to_t(obs),R.to_t(a)), 'RGB MAE',np.abs(obs.astype(float)-a).mean(),
          'clean downsample residual echoes',edge_alpha(comp),flush=True)
scores=[]
for idx,h in enumerate(R.fit_hr()[40:]):
    h=np.ascontiguousarray(h[:len(h)//8*8,:h.shape[1]//8*8])
    clean,modeled=R.bicubic(h),degrade(h)
    row=[]
    for n in [original,edited]:
        for l in [clean,modeled]:
            # Use overlapping tiles with a 32 LR-pixel halo and collect full-image MSE.
            H,W=l.shape[:2]
            total=0.; cnt=0
            for y in range(0,H,168):
                for x in range(0,W,168):
                    ya,xa=max(0,y-32),max(0,x-32)
                    y1,x1=min(H,y+168),min(W,x+168)
                    z=sr(n,l[ya:min(y1+32,H),xa:min(x1+32,W)])
                    v0,v1=max(1,y),min(y1,H-1)
                    u0,u1=max(1,x),min(x1,W-1)
                    z=z[:,4*(v0-ya):4*(v1-ya),4*(u0-xa):4*(u1-xa)]
                    ref=R.to_t(h[4*v0:4*v1,4*u0:4*u1])
                    z=(torch.round(z.clamp(0,1)*255.)/255-ref)
                    err=(z*torch.tensor([65.481,128.553,24.966],device='cuda')[:,None,None]).sum(0)
                    total+=float(err.double().square().sum());cnt+=err.numel()
            row.append(10*np.log10(255**2/(total/cnt)))
    scores.append(row)
    print(idx+40,'base clean/source, edit clean/source',np.round(row,3),flush=True)
s=np.asarray(scores)
print('whole image mean',s.mean(0),'delta',np.round(s[:,2:]-s[:,:2],3),'mean delta',(s[:,2:]-s[:,:2]).mean(0))


