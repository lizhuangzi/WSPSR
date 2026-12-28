"""Evaluate the saved edit on full held-out scenes and all provided target inputs."""
import torch
import numpy as np
import os
import torch.nn.functional as F
import resolve as R
from degrade import degrade


def infer(net, a):
    x = R.to_t(a)[None]
    _, _, h, w = x.shape
    result = x.new_empty(3, 4*h, 4*w)
    for y in range(0,h,160):
        for z in range(0,w,160):
            endy, endz = min(y+160,h), min(z+160,w)
            y0, z0 = max(y-24,0), max(z-24,0)
            tile = x[:,:,y0:min(endy+24,h),z0:min(endz+24,w)]
            sr = net(tile)[0]
            result[:,4*y:4*endy,4*z:4*endz] = sr[:,4*(y-y0):4*(endy-y0),4*(z-z0):4*(endz-z0)]
    return result


def sample_errors(sr, lr, held=None):
    render = R.to_t(degrade(R.to_img(sr)))*255
    d = render - R.to_t(lr)*255
    use = torch.zeros_like(d,dtype=torch.bool)
    use[0,::2,::2] = True
    use[1,::2,1::2] = True
    use[1,1::2,::2] = True
    use[2,1::2,1::2] = True
    use[:,:4] = False
    use[:,-4:] = False
    use[:,:,:4] = False
    use[:,:,-4:] = False
    if held is not None:
        use &= held
    maes = [float(d[k][use[k]].abs().mean()) for k in range(3)]
    return maes, float(d[use].square().mean().sqrt())


def interpolate_mosaic(x):
    b=torch.zeros_like(x)
    b[0,::2,::2]=x[0,::2,::2]; b[1,::2,1::2]=x[1,::2,1::2]
    b[1,1::2,::2]=x[1,1::2,::2]; b[2,1::2,1::2]=x[2,1::2,1::2]
    kernels=x.new_tensor([[[1,2,1],[2,4,2],[1,2,1]],[[0,1,0],[1,4,1],[0,1,0]],[[1,2,1],[2,4,2],[1,2,1]]])[:,None]/4
    return F.conv2d(F.pad(b[None],(1,1,1,1),"reflect"),kernels,groups=3)[0]


def hide_samples(a, i):
    # Remove 1/64 of native observations, replace from four same-color neighbors,
    # then reinterpolate. Evaluate the deleted samples against their actual values.
    x = (R.to_t(a)*255).round()
    c,h,w=x.shape
    hold=torch.zeros_like(x,dtype=torch.bool)
    rng=np.random.RandomState(i+300)
    sites=np.stack(np.meshgrid(np.arange(4,h-7,8),np.arange(4,w-7,8),indexing="ij"),-1).reshape(-1,2)
    sites=sites+rng.randint(6,size=sites.shape)
    y,z=torch.as_tensor(sites,device=x.device).T
    hold[y.remainder(2)+z.remainder(2),y,z]=True
    local=(x.roll(2,1)+x.roll(-2,1)+x.roll(2,2)+x.roll(-2,2))/4
    x=torch.where(hold,local,x)
    out=interpolate_mosaic(x)
    return R.to_img(out/255), hold


def sensitivity(hrs, base, net):
    # Score plausible departures from the fitted optics on a common center
    # crop of every held-out scene. This diagnostic never updates weights.
    for sigma, center in [(1.8,1.5),(2.15,1.5),(2.5,1.5),(2.15,0.0)]:
        rows=[]
        for i in range(4,50,5):
            h=hrs[i]; y,x=[(s-512)//2 for s in h.shape[:2]]
            gt=R.to_t(h[y:y+512,x:x+512])
            k=torch.exp(-0.5*((torch.arange(-8,12,device=gt.device)-center)/sigma).square())
            k=k/k.sum()
            v=F.conv2d(F.pad(gt[None],(8,8,0,0),"reflect"),
                       k.view(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3)
            v=F.conv2d(F.pad(v,(0,0,8,8),"reflect"),
                       k.view(1,1,-1,1).expand(3,1,-1,1),stride=(4,1),groups=3)
            lr=(interpolate_mosaic(v[0])*255).round().clamp(0,255)[None]/255
            rows.append([R.psnr_y(model(lr)[0],gt,border=24) for model in (base,net)])
        pair=np.mean(rows,axis=0)
        print("optics sensitivity",sigma,center,pair.round(3),"gain",round(pair[1]-pair[0],3),flush=True)


def main():
    torch.backends.cudnn.allow_tf32=True
    for h,w in [(8,8),(16,24),(56,8)]:
        solid=np.empty((h,w,3),dtype=np.uint8)
        solid[:]=[0,127,255]
        lr=degrade(solid)
        assert lr.shape==(h//4,w//4,3) and lr.dtype==np.uint8
        assert np.all(lr==[0,127,255])
    print("RGB constant, shape and dtype checks passed",flush=True)
    base=R.load().to(memory_format=torch.channels_last)
    net=R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load("submission/edited.pt",map_location="cpu",weights_only=True),strict=True)
    hrs=R.fit_hr()
    vals=[]
    for i in range(4,50,5):
        h=hrs[i];h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        hr=R.to_t(h)
        vals.append([[R.psnr_y(infer(m,l),hr) for m in [base,net]] for l in [degrade(h),R.bicubic(h)]])
        print("full holdout",i,np.round(vals[-1],3).tolist(),flush=True)
    vals=np.array(vals)
    print("full mean original/edit",vals.mean(0),"full mean gains",(vals[:,:,1]-vals[:,:,0]).mean(0),flush=True)
    observations=[]; hidden=[]
    for i,a in enumerate(R.targets()):
        corrupted,mask=hide_samples(a,i)
        observations.append([sample_errors(infer(m,a),a)[1] for m in (base,net)])
        hidden.append([sample_errors(infer(m,corrupted),a,mask)[1] for m in (base,net)])
        print("real",i,"forward RMSE",np.round(observations[-1],2),"hidden RMSE",np.round(hidden[-1],2),flush=True)
    print("real mean RMSE",np.mean(observations,0),"hidden mean",np.mean(hidden,0),flush=True)
    print("five held-out targets",np.mean(observations[15:],0),"hidden mean",np.mean(hidden[15:],0),flush=True)
    synth=[degrade(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for i,h in enumerate(hrs) if i%5!=4]
    t,s=R.profile(R.targets()),R.profile(synth)
    zscores=[]
    for key in t:
        z=(s[key].mean()-t[key].mean())/(s[key].var(ddof=1)/len(s[key])+t[key].var(ddof=1)/len(t[key])+1e-12)**.5
        print("profile",key,round(t[key].mean(),3),round(s[key].mean(),3),round(z,2))
        zscores.append(abs(z))
    print("mean absolute z",np.mean(zscores))
    sensitivity(hrs,base,net)


def boundary_errors(a):
    x=(R.to_t(a)*255).round()
    b=torch.zeros_like(x);m=torch.zeros_like(x)
    m[0,::2,::2]=1;m[1,::2,1::2]=1;m[1,1::2,::2]=1;m[2,1::2,1::2]=1
    b=x*m;k=x.new_tensor([[[1,2,1],[2,4,2],[1,2,1]],[[0,1,0],[1,4,1],[0,1,0]],[[1,2,1],[2,4,2],[1,2,1]]])[:,None]
    def con(y,mode):
        return F.conv2d(F.pad(y[None],(1,1,1,1),mode=mode),k,groups=3)[0]
    bd=m.eq(0);bd[:,1:-1,1:-1]=False
    res=[]
    for mode in ['reflect','constant','replicate']:
        out=con(b,mode)/con(m,mode)
        dif=(out-x).abs()
        res.append([dif[bd].mean().item(),(dif[bd]>.7501).float().mean().item(),(dif[:,2:-2,2:-2]>.7501).float().mean().item(),dif[bd].max().item()])
    return res
if __name__=="__main__":
    main()
    print('boundary mean per method [MAE, over .75, interior over .75, max]',
          np.round(np.mean([boundary_errors(a) for a in R.targets()],0),4))
    from adapt import CURRENT, PROGRESS, SEGMENTS
    if os.path.exists(PROGRESS):
        with np.load(PROGRESS) as state:
            finished = int(state["next_stage"]) > len(SEGMENTS)
        if finished and os.path.exists(CURRENT):
            os.remove(CURRENT)
            print("Removed intermediate resumption weights after verification.")


