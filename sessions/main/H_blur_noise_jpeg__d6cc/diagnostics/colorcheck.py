import torch, numpy as np
import torch.nn.functional as F
import resolve as R
from pilot_model import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def features(a):
    x=R.to_t(a)*255
    y=x[0]*.299+x[1]*.587+x[2]*.114
    h,w=y.shape
    v,u=torch.meshgrid(torch.linspace(-1,1,h,device='cuda'),torch.linspace(-1,1,w,device='cuda'),indexing='ij')
    r2=u*u+v*v
    sm=lambda t,k:F.avg_pool2d(t[None,None],k,1,k//2)[0,0]
    cb=(x[2]-y)*.564
    cr=(x[0]-y)*.713
    grad=sm(y,3)
    gx=(grad.roll(-1,1)-grad.roll(1,1))*.5
    gy=(grad.roll(-1,0)-grad.roll(1,0))*.5
    pos=((u.abs()<.95)&(v.abs()<.95))
    # Fit high-passed chroma to band-passed luma slopes and radial luma slope.
    band=lambda z:z-sm(z,11)
    design=torch.stack([band(gx),band(gy),band(u*gx+v*gy),band(grad)],-1)[pos]
    target=torch.stack([band(cb),band(cr)],-1)[pos]
    coef=torch.linalg.lstsq(design,target).solution
    out=[y[r2>.85].mean()-y[r2<.28].mean(),coef[0,0],coef[0,1],coef[1,0],coef[1,1],coef[2,0],coef[2,1]]
    for low,high in [(0,16),(16,64),(64,128),(128,200),(200,235),(235,256)]:
        mask=(y>=low)&(y<high)
        c=torch.maximum(cb.abs(),cr.abs())[mask]
        out.append((c<1.8).float().mean())
    # Sensor noise proxy in the flattest 5 percent of 8x8 luma blocks.
    by=y.unfold(0,8,8).unfold(1,8,8)
    dev=by.std((-2,-1)).flatten()
    out.extend(torch.quantile(dev,torch.tensor([.05,.20,.5],device='cuda')))
    return torch.stack(out).cpu().numpy()
for name,ims in [('target',R.targets()),('jpeg',[degrade(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr(38)])]:
    vals=np.stack([features(a) for a in ims])
    print(name,'mean, median, standard error')
    print(np.nanmean(vals,0),np.nanmedian(vals,0),np.nanstd(vals,0)/np.isfinite(vals).sum(0)**.5)
    print('vignette',vals[:,0])


def check_model(net, ims):
    vals=[]
    w=torch.tensor([.299,.587,.114],device='cuda')[:,None,None]
    for a in ims:
        p=144
        y,x=((n-p)//32*16 for n in a.shape[:2])
        z=a[y:y+p,x:x+p]
        obs=R.to_t(z)
        sr=R.to_img(net(obs[None])[0])
        sim=R.to_t(degrade(sr))
        resid=((sim-obs)*w).sum(0)[8:-8,8:-8]
        vals.append(float(-10*torch.log10(resid.square().mean()+1e-12)))
    return np.round(vals,2)


net=R.load().to(memory_format=torch.channels_last)
t=R.targets()
m=[degrade(a[:a.shape[0]//8*8,:a.shape[1]//8*8]) for a in R.fit_hr()[38:45]]
for label in ('original','pilot'):
    if label=='pilot':
        net.load_state_dict(torch.load('work/pilot.pt',map_location='cpu',weights_only=True))
    for domain,ims in [('target',t),('modeled',m)]:
        c=check_model(net,ims)
        print(label,domain,'cycle mean',c.mean(),'per scene',c,flush=True)
