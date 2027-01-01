import numpy as np, torch, cv2, resolve as R
import torch.nn.functional as F
a=R.targets()[0]
cv2.imwrite('work/preview.jpg',a[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])
x=(R.to_t(a)*255)[None].round()
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def pr(a):return a.cpu().numpy()
print('rgb averages 5x8',pr(F.adaptive_avg_pool2d(x,(5,8))[0].round().permute(1,2,0)))
def noise(x):
    y=F.avg_pool2d(x,7,1)
    v=(F.avg_pool2d(x*x,7,1)-y*y).clamp_min(0).sqrt()
    res=x[:,:,3:-3,3:-3]-y
    hp=(x[:,:,3:-3,3:-3]+x[:,:,4:-2,4:-2]-x[:,:,3:-3,4:-2]-x[:,:,4:-2,3:-3])*.5
    for j in range(3):
        for lo,hi in [(0,3),(3,30),(30,64),(64,100),(100,160),(160,220),(220,255)]:
            mask=(y[:,j]>=lo)&(y[:,j]<hi)
            if mask.sum()<20:continue
            vv=v[:,j][mask].quantile(.12)
            mask &= v[:,j]<=vv
            print(j,lo, int(mask.sum()),round(float(vv),2),'sd,hp,mean',pr(torch.stack([z[:,j][mask].std() for z in [res,hp]])),float(res[:,j][mask].mean()))
noise(x)
for j in range(3):
    c=x[0,j]
    near=F.max_pool2d(c[None,None],11,1)[0,0]<5
    if near.sum():
        sl=c[5:-5,5:-5]
        print('dark',j,int(near.sum()),pr(torch.bincount(sl[near].long(),minlength=6)))
        print('corr', [round(float(((sl[near]-sl[near].mean())*(c[5+dy:c.shape[0]-5+dy,5+dx:c.shape[1]-5+dx][near]-sl[near].mean())).mean()/sl[near].var()),3) for dy,dx in [(0,1),(1,0),(1,1),(0,2),(0,3),(0,4)]])
print('red floor conditioned on GB')
for j in [1,2]:
 print([round(float((x[:,0][(x[:,j]>=lo)&(x[:,j]<lo+16)]<3).float().mean()),2) for lo in range(0,256,16)])

