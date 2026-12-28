import numpy as np
import torch
import torch.nn.functional as F
import resolve as R

def measure(im):
    c=R.to_t(im)*255
    y=(c*c.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
    rgb=torch.cat([c,y[None],(c[0]-y)[None],(c[2]-y)[None]])
    h,w=y.shape
    v=rgb[:,:h//8*8,:w//8*8]
    grad=v-v.roll(1,-1)
    grad[:,:,:1]=0
    phases=grad.abs().reshape(6,-1,8).mean(1)
    phase=phases/phases.mean(1)[:,None].clamp_min(.00001)
    blocks=v.unfold(1,8,8).unfold(2,8,8).contiguous().reshape(6,-1,8,8)
    t=torch.arange(8,device=c.device)
    cos=torch.cos(torch.pi/8*(t+.5)[None]*t[:,None])*.5
    cos[0]*=2**-.5
    dct=(cos@(blocks-128)@cos.T)
    qdata=[]
    for a,b in [(0,0),(0,1),(1,2),(2,2),(3,3),(4,4),(6,7)]:
        v1=dct[3,:,a,b]
        q=torch.arange(2,65,device=c.device)
        frac=(v1[:,None]/q)
        fit=torch.cos(2*torch.pi*frac)[v1.abs()>2].mean(0)
        idx=fit.argmax()
        qdata.extend([q[idx].item(),round(fit[idx].item(),2)])
    smooth=F.avg_pool2d(F.pad(y[None,None],(2,2,2,2),mode='reflect'),5,1)[0,0]
    hp=y-smooth
    patches=hp[:h//8*8,:w//8*8].reshape(h//8,8,w//8,8).permute(0,2,1,3).reshape(-1,64)
    rough=patches.std(1)
    cc=[]
    for aa,bb in [(0,1),(2,1)]:
        gx=c[:,:,2:]-c[:,:,:-2]
        gx=gx[:,2:-2,2:-2]
        aa1=gx[aa,2:-2,2:-2]
        cc.append([round(F.cosine_similarity(aa1.flatten(),gx[bb,2:-2,2+shift:gx.shape[-1]-2+shift].flatten(),dim=0).item(),3) for shift in [-2,-1,0,1,2]])
    return phase[[3,4]].cpu().numpy(),qdata,torch.quantile(rough,c.new_tensor([.05,.25,.5])).tolist(),cc
for label,ims in [('source',R.targets()),('generic',[R.bicubic(h) for h in R.fit_hr(16)])]:
    phases=[]
    for i,im in enumerate(ims):
        p,q,r,cc=measure(im)
        phases.append(p)
        if i<8:print(label,i,'jpeg',q,'rough',np.round(r,2),'rgb',cc)
    print(label,'grid',np.round(np.mean(phases,axis=0),2))
