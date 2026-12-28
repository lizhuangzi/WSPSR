import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=150)

def render(net, lr):
    h,w=lr.shape[:2]
    x=R.to_t(lr)[None].contiguous(memory_format=torch.channels_last)
    y=torch.empty(3,h*4,w*4,device='cuda')
    with torch.autocast('cuda',dtype=torch.float16):
        for i in range(0,h,192):
            for j in range(0,w,192):
                a,b=max(i-16,0),max(j-16,0)
                e,f=min(i+192,h),min(j+192,w)
                pred=net(x[:,:,a:min(e+16,h),b:min(f+16,w)])[0]
                y[:,4*i:4*e,4*j:4*f]=pred[:,4*(i-a):4*(e-a),4*(j-b):4*(f-b)]
    return y

def alignment(x):
    # NCC of fine RGB detail on the green reference grid.
    residual=x-F.avg_pool2d(F.pad(x[None],(1,1,1,1),'reflect'),3,1)[0]
    return [float(F.cosine_similarity(residual[c].flatten(),residual[1].flatten(),dim=0)) for c in [0,2]]

def register(x):
    c,h,w=x.shape
    y=(torch.arange(h,device='cuda')+.5)*2/h-1
    u=(torch.arange(w,device='cuda')+.5)*2/w-1
    yy,xx=torch.meshgrid(y,u,indexing='ij')
    grid=torch.stack((xx,yy),-1)
    scales=x.new_tensor([.988,1.,1.012])[:,None,None,None]
    return F.grid_sample(x[:,None],grid[None]/scales,align_corners=False,padding_mode='reflection')[:,0]

def evaluate(model_check=True,real=True):
    base=R.load().to(memory_format=torch.channels_last)
    edited=R.load().to(memory_format=torch.channels_last)
    edited.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True),strict=True)
    if model_check: R.compare(degrade,30)
    db=[]
    for i,h in enumerate(R.fit_hr()[40:]):
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        t=R.to_t(h)
        scores=[]
        for l in [degrade(h),R.bicubic(h)]:
            for net in [base,edited]:
                scores.append(R.psnr_y(render(net,l),t))
        db.append(scores)
        print('held',40+i,np.round(scores,3),flush=True)
    print('mean model/base/edit, ordinary/base/edit',np.mean(db,axis=0),'deltas',np.array(db)[:,1::2]-np.array(db)[:,::2])
    if real:
        stats=[]
        for lr in R.targets():
            x=R.to_t(lr)
            aligned=register(x)
            row=alignment(x)
            for net in [base,edited]:
                z=render(net,lr)[None]
                low=F.interpolate(z,scale_factor=.25,mode='bicubic',align_corners=False,antialias=True)[0].clamp(0,1)
                row+=alignment(low)
                # Low-pass both images to tolerate unknown fine reconstruction.
                err=F.avg_pool2d((low-aligned)[None],5,1)[0,:,4:-4,4:-4]
                row+=[float(err.square().mean().sqrt()*255)]
            stats.append(row)
        print('target: raw rg/bg, base rg/bg + alignment RMSE, edited rg/bg + RMSE',np.mean(stats,0))
if __name__=='__main__':
    evaluate()

import torch, resolve as R, numpy as np
import torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=4,suppress=True,linewidth=170)
def score(im):
    x=R.to_t(im)[None]
    h,w=x.shape[-2:]
    yy,xx=torch.meshgrid((torch.arange(h,device='cuda')+.5)*2/h-1,(torch.arange(w,device='cuda')+.5)*2/w-1,indexing='ij')
    grid=torch.stack((xx,yy),dim=-1)[None]
    hp=lambda t:t-F.avg_pool2d(F.pad(t,(2,2,2,2),'reflect'),5,1)
    g=x[:,1:2]
    result=[]
    for c,sgn in [(0,-1),(2,1)]:
        y=x[:,c:c+1]; y=hp(y)
        scores=[]
        for mag in [.010,.011,.012,.013,.014]:
            for mode in ['bilinear','bicubic']:
                z=hp(F.grid_sample(g,grid*(1+sgn*mag),align_corners=False,mode=mode,padding_mode='reflection'))
                # correlation of local details excludes color offsets and accommodates local gain
                pool=lambda t:F.avg_pool2d(t,16,16)
                corr=(pool(y*z)/(pool(y*y)*pool(z*z)+1.e-13).sqrt()).flatten()
                ok=(pool(y*y).flatten()>.0003)&(pool(z*z).flatten()>.0003)
                scores.append(float(corr[ok].quantile(.75)) if ok.any() else 0.)
        result.append(scores)
    # blue mirror or replication at corners?
    v=x[0,2].T
    diff=torch.stack([(v[i+1]-v[i]).square().mean().sqrt() for i in range(6)])
    edge = [float(k/diff[-1].clamp(min=.0001)) for k in diff]
    return result,edge
for k,imgs in [('real',R.targets()),('model',[degrade(h) for h in R.fit_hr(20)])]:
    v,e=zip(*[score(a) for a in imgs])
    print(k,'local aligned correlation both interpolations per scale',np.mean(v,0),'blue left derivative by column',np.median(e,0))

