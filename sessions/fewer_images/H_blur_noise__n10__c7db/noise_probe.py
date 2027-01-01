import resolve as R
import torch, numpy as np, math
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=160)
d='cuda'
v=torch.arange(8,device=d)
D=torch.cos(math.pi/8*(v[None,:]+.5)*v[:,None])*.5
D[0]/=2**.5
def blocks(a):
    x=(R.to_t(a)*255).unfold(1,8,8).unfold(2,8,8).reshape(3,-1,8,8)
    return D@x@D.T
def describe(imgs,name):
    blocks_all=[]
    all_spec=[]
    for a in imgs:
        z=blocks(a)
        blocks_all.append(z)
        ac=z.clone()
        ac[:,:,:2,:2]=0
        # cross-power cancels independent noise in expectation; scene dominant in middle band
        s=(ac[0]*ac[1]+ac[2]*ac[1])/2
        all_spec.append(s.mean(0)/s[:,2,1].mean())
        print(name,'mean, RGB quantiles', np.round(a.mean((0,1)),1),np.percentile(a[::4,::4],[.1,10,50,90,99.9]), 'HF std',z[:,:,4:,4:].flatten(2).std(2).median(1).values.cpu().numpy()) if name=='target' else None
    z=torch.cat(blocks_all,1)
    print(name,'normalized cross spec',np.median(torch.stack(all_spec).cpu().numpy(),0))
    mean=z[:,:,0,0]/8
    low=z[:,:,:3,:3].clone()
    low[:,:,0,0]=0
    energy=low.square().mean((-1,-2)).sqrt()
    for c in range(3):
        for lim in [9,30]:
            good=energy[c]<lim
            print(name,c,'low-mid energy limit',lim)
            for lo,hi in [(0,8),(8,16),(16,32),(32,50),(50,75),(75,105),(105,145),(145,180),(180,215),(215,242),(242,256)]:
                s=z[c,(mean[c]>lo)&(mean[c]<hi)&good]
                if len(s)<10:continue
                hf=s[:,4:,4:].reshape(-1)
                qs=torch.quantile(hf,torch.tensor([.01,.1,.25,.5,.75,.9,.99],device=d))
                print(int((lo+hi)/2),len(s),qs.cpu().numpy(),round(float(s[:,0,7].std()),2),round(float(s[:,7,0].std()),2))
    good=(energy.mean(0)<12)&(mean.min(0).values>20)&(mean.max(0).values<228)
    n=z[:,good,4:,4:].flatten(1)
    print(name,'cov',torch.cov(n).cpu().numpy())
    print(name,'spectrum flat',z[:,good].square().mean((0,1)).sqrt().cpu().numpy(),flush=True)
describe(R.targets(),'target')
describe([R.bicubic(a) for a in R.fit_hr(20)],'bicubic')
