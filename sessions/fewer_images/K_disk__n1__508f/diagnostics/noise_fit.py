import torch, cv2, numpy as np, resolve as R
from scipy.optimize import minimize
from scipy.stats import norm, multivariate_normal
from scipy.signal import convolve
np.set_printoptions(precision=4,suppress=True,linewidth=200)
a=R.targets()[0]
for ys,xs in [(slice(0,48),slice(0,510)),(slice(0,48),slice(0,100)),(slice(0,48),slice(200,310)),(slice(0,48),slice(410,510)),(slice(175,248),slice(2,57)),(slice(180,237),slice(460,510)),(slice(8,39),slice(17,97))]:
    q=a[ys,xs,0].astype(float)
    c=np.bincount(q.astype(int).ravel(),minlength=5)
    print("sky",q.shape,q.mean(),q.std(), c[:6], "pairs")
    for v in [q,q.T]:
        print(np.bincount((v[:,1:]*5+v[:,:-1]).astype(int).ravel(),minlength=25)[:25].reshape(5,5))
# theoretical single stage filters and marginal response to noise added before filter (rectification at black).
q=a[:46,:,0]
q=q.ravel()
print('dark samples by patch fraction')
sky=[]
for top in range(0,32,8):
    for left in range(0,496,16):
        b=a[top:top+16,left:left+16,0]
        sky.append([b.mean(),(b==0).mean(),(b==1).mean(),(b==2).mean(),(b==3).mean(),(b[:,1:]*0+((b[:,1:]==2)&(b[:,:-1]==2))).mean()])
print(np.quantile(sky,[0,.1,.5,.9,1.],axis=0))
print('dark empirical moments ratio across areas')
# low-frequency smooth gradient residual covariance for all channels
import torch.nn.functional as F
for label,reg in [('top',a[:46]),('bottom',a[178:250,2:60]),('right',a[175:246,457:509])]:
    t=R.to_t(reg)[None]*255
    k=torch.arange(-7,8,device='cuda')/3
    k=torch.exp(-k*k/2);k=k/k.sum()
    r=(t-F.conv2d(F.pad(t,(7,7,7,7),'reflect'),(k[:,None]*k).expand(3,1,15,15),groups=3))[0,:,5:-5,5:-5].cpu().numpy()
    for c in r:
        print(label,"cov",np.round([[np.mean(c[3:-3,3:-3]*c[3+dy:c.shape[0]-3+dy,3+dx:c.shape[1]-3+dx]) for dx in [0,1,2,3]] for dy in [0,1,2]],4))
# use on-GPU MC, constant black plus clipped HR noise then blur/downsample.
def sim(sigma, noise, mode):
    gen=torch.Generator(device='cuda').manual_seed(42)
    x=(torch.randn((1,1,1536,1536),device='cuda',generator=gen)*noise).clamp(0,255)
    if sigma>0:
        g=torch.arange(-12,13,device='cuda')/sigma;g=(-g*g/2).exp();g/=g.sum()
        x=F.conv2d(x,g.view(1,1,1,-1),padding=(0,12));x=F.conv2d(x,g.view(1,1,-1,1),padding=(12,0))
    if mode=='area': x=F.avg_pool2d(x,4)
    else: x=F.interpolate(x,scale_factor=.25,mode=mode,antialias=True,align_corners=False)
    q=x[0,0,5:-5,5:-5].round()
    return np.round([float(x.std()),float(q.mean()),float((q==0).float().mean()),float((q==2).float().mean()),float((q==3).float().mean()),float((q[:,1:]-q.mean()).mul(q[:,:-1]-q.mean()).mean())],4)
for noise in [2.7,2.9,3.0]:
    for mode in ['bicubic','bilinear','area']:
        for sigma in [0,1.4,2.,2.5]:
            print('sim',noise,mode,sigma,sim(sigma,noise,mode))

