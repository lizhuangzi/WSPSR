import numpy as np,torch,resolve as R
import torch.nn.functional as F
from adapt import Y,inv_response
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def local(a,k=15):
    return F.avg_pool2d(F.pad(a,(k//2,)*4,mode='reflect'),k,1)
def features(a,base):
    x=R.to_t(a)[None];yb=(base*Y).sum(1,keepdim=True)
    y=(x*Y).sum(1,keepdim=True)
    up=F.interpolate(y,scale_factor=4,mode='bicubic',align_corners=False)
    res=F.avg_pool2d((up-yb).square(),4,4)
    risk=(local(res)+1e-10).sqrt()
    hp=y-local(y,3)
    risk2=(local(hp.square())+1e-10).sqrt()
    # Saturated red beyond the fitted cap excludes a source patch.
    redmax=F.max_pool2d(x[:,:1],41,1,20)
    redgate=((235/255-redmax)*255).clamp(0,1)
    # Truly achromatic flat fields are common in ordinary inputs.
    chroma=(x-x[:,1:2]).abs().mean(1,keepdim=True)
    graygate=(local(chroma,15)*255-.25).clamp(0,1)
    inv=R.to_t(inv_response(a))[None]
    prior=((inv-x)*Y).sum(1,keepdim=True)
    return risk,risk2,redgate,graygate,prior
def probe():
    orig=R.load().to(memory_format=torch.channels_last)
    ed=R.load().to(memory_format=torch.channels_last)
    ed.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    scenes=[]
    for h in R.fit_hr(46)[40:]:
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        yr=(R.to_t(h)[None]*Y).sum(1,keepdim=True)
        variants=[]
        for a in [R.bicubic(h),degrade(h)]:
            x=R.to_t(a)[None]
            with torch.autocast('cuda',dtype=torch.float16):
                base=orig(x).float().clamp(0,1)
                edited=ed(x).float().clamp(0,1)
            err=(base*Y).sum(1,keepdim=True)-yr
            de=((edited-base)*Y).sum(1,keepdim=True)
            base_mse=err[:,:,4:-4,4:-4].square().mean()
            er_lr=F.avg_pool2d(err,4,4)
            de_lr=F.avg_pool2d(de,4,4)
            variants.append((base_mse,er_lr,de_lr,*features(a,base)))
        scenes.append(variants)
    best=[]
    for mix in [0.,.35,.70,1.]:
        for amount in [.20,.35,.50,.70,1.,1.4,2.]:
            for riskmix in [0,.5,1.]:
                for gated in [0,1,2]:
                    scores=[]
                    for scene in scenes:
                        row=[]
                        for mse,err,edit,risk,risk2,red,gray,prior in scene:
                            scale=.0005+amount*((1-riskmix)*risk+riskmix*risk2)
                            correction=prior.clamp(-scale,scale)
                            if gated:correction=correction*red
                            if gated==2:correction=correction*gray
                            total=edit*mix+correction
                            ms=mse+(2*err*total+total.square())[:,:,1:-1,1:-1].mean()
                            row.append(float(-10*(ms/mse).log10()))
                        scores.append(row)
                    v=np.array(scores);m=v.mean(0)
                    if m[0]>=-.70 and v[:,0].min()>=-2.8:
                        best.append((round(m[1],3),round(m[0],3),mix,amount,riskmix,gated,np.round(v[:,0],2).tolist(),np.round(v[:,1],2).tolist()))
    print('best risk-limited oracle blends',sorted(best,reverse=True)[:10],flush=True)
    print('best analytic alone',sorted([z for z in best if z[2]==0],reverse=True)[:3],flush=True)
if __name__=='__main__':probe()

