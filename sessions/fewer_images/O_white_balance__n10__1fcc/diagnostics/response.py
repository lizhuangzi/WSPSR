import numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=200)
def samples(a):
 x=R.to_t(a)*255.
 # 5x5 neighborhood, isotropic second derivative as representative detail
 mean=F.avg_pool2d(x[None],5,stride=1)[0]
 h=x[:,2:-2,2:-2]-mean
 def avg(t):return F.avg_pool2d(t[None],7,3)[0]
 norm=avg(h*h).clamp_min(.01).sqrt()
 rg=avg(h[0:1]*h[1:2])/(norm[0]*norm[1])
 gb=avg(h[2:3]*h[1:2])/(norm[2]*norm[1])
 return torch.cat([avg(mean),norm,rg,gb]).flatten(1).T
def estimate(ims):
 a=torch.cat([samples(a) for a in ims])
 for i in (0,2):
    mask=(a[:,6+(i==2)]>.985)&(a[:,4]>2)&(a[:,4]<25)&(a[:,:3].min(1).values>4)&(a[:,:3].max(1).values<246)
    x=a[mask]
    print('channel',i,len(x))
    for l,h in [(5,25),(25,50),(50,90),(90,140),(140,185),(185,220),(220,250)]:
        for ratio in [(.3,.65),(.7,.85),(.94,1.06),(1.15,1.4),(1.6,2.3)]:
            v=x[(x[:,1]>l)&(x[:,1]<h)&(x[:,i]/x[:,1]>ratio[0])&(x[:,i]/x[:,1]<ratio[1])]
            if len(v)>20:print(l,ratio[0],len(v),np.round(torch.stack([v[:,i]/v[:,1], v[:,3+i]/v[:,4]]).median(1).values.cpu().numpy(),3),end=' | ')
        print()
T=R.targets()
print('TARGET');estimate(T)
print('BICUBIC');estimate([R.bicubic(a) for a in R.fit_hr(30)])
# Binned means and variance of flat red in sky; list line samples crossing it
a=T[0]
for j in [0,5,10,30,80,150,250,330]:
 print('sky',j,a[j,::20].T)
# quantiles for green and white image levels
for name,ims in [('real',T),('base',[R.bicubic(a) for a in R.fit_hr(30)])]:
 v=torch.stack([torch.quantile(R.to_t(a).mean(0).flatten(),torch.tensor([.01,.1,.25,.5,.75,.9,.99],device='cuda')) for a in ims])
 print(name,'quantiles',v.mean(0).cpu().numpy(),v.std(0).cpu().numpy()/len(ims)**.5)

