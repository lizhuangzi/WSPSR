import torch, numpy as np, resolve as R
import torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=2,suppress=True)
def summary(ims,align):
    hist=torch.zeros(5,41,41,device='cuda')
    byscene=[]
    for a in ims:
        x=R.to_t(a)*255
        c,h,w=x.shape
        if align:
            y=torch.linspace(-1,1,h,device='cuda');u=torch.linspace(-1,1,w,device='cuda')
            yy,xx=torch.meshgrid(y,u,indexing='ij')
            g=torch.stack([xx,yy],-1)[None]/x.new_tensor([.988,1,1.012])[:,None,None,None]
            x=F.grid_sample(x[:,None],g,align_corners=True,mode='bilinear',padding_mode='reflection')[:,0]
        x=F.avg_pool2d(x[None],5,2)[0]
        rg,bg=(x[0]-x[1]).round().long(),(x[2]-x[1]).round().long()
        scene=[]
        for i,(l,r) in enumerate([(0,30),(30,90),(90,180),(180,225),(225,256)]):
            mask=(x[1]>=l)&(x[1]<r)&(rg.abs()<=20)&(bg.abs()<=20)
            counts=torch.bincount((rg[mask]+20)*41+bg[mask]+20,minlength=41**2).reshape(41,41).float()
            hist[i]+=counts/counts.sum().clamp(min=1)
            scene.append(tuple(np.array(np.unravel_index(int(counts.argmax()),(41,41)))-20))
        byscene.append(scene)
    for a in hist:
        p=F.avg_pool2d(a[None,None],3,1,padding=1)[0,0]
        idx=int(p.argmax())
        print((idx//41-20,idx%41-20),end=' ')
    print('individual bright neutral modes',np.array(byscene)[:,-1].tolist())
for tag,ims,align in [('target',R.targets(),True),('generic',[R.bicubic(h) for h in R.fit_hr(35)],False)]:
    print(tag);summary(ims,align)

