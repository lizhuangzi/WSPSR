import torch, numpy as np, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def analyze(a,i):
    x=(R.to_t(a)*255).round()
    hp=x-F.avg_pool2d(F.pad(x[None],(1,1,1,1),mode='reflect'),3,1)[0]
    phase=torch.stack([hp[:,r::2,c::2].square().mean((1,2)) for r in (0,1) for c in (0,1)],1)
    hz=(torch.roll(x,1,2)+torch.roll(x,-1,2))/2
    vt=(torch.roll(x,1,1)+torch.roll(x,-1,1))/2
    dg=(torch.roll(hz,1,1)+torch.roll(hz,-1,1))/2
    mats=[]
    for z in [hz,vt,(hz+vt)/2,dg]:
        mats.append(torch.stack([(x-z)[:,4+r:-4:2,4+c:-4:2].abs().mean((1,2)) for r in (0,1) for c in (0,1)],1))
    if i in [0,1,2,3]:
        print(i, 'phase',phase.cpu().numpy(), 'bilinear MAE by channel x phase',torch.stack(mats).cpu().numpy())
    q=torch.quantile(x.flatten(1),torch.tensor([.001,.01,.5,.99,.999,1.],device=x.device),dim=1)
    h=torch.stack([torch.bincount(u.flatten().long(),minlength=256) for u in x])
    print(i,'strong phase',phase.argmax(1).tolist(),'quantiles',q.T.cpu().numpy().astype(int).tolist(),'high modes', (h[:,195:].argmax(1)+195).tolist(),'corner',x[:,0,0].tolist())
    if i in [0,1,2,3,9,11,18]:
        # frequent colors in smooth bright and dark patches
        rgb=x.int();code=rgb[0]*65536+rgb[1]*256+rgb[2]
        for mask in [x.mean(0)>160,x.mean(0)<45]:
            u,n=code[mask].unique(return_counts=True)
            idx=n.argsort(descending=True)[:5]; v=u[idx]
            print('modes',torch.stack([v//65536,(v//256)%256,v%256,n[idx]],dim=1).tolist())
for i,a in enumerate(R.targets()): analyze(a,i)

