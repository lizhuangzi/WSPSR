import numpy as np,torch,torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=4,suppress=True)
def sim(base, corr, noise, blur, mid_clip=True):
    d='cuda'
    rng=torch.Generator(device=d).manual_seed(508)
    # all three planes are independent repetitions at a constant input.
    x=torch.randn((1,3,1024,1536),device=d,generator=rng)
    k=torch.arange(-3,4,device=d)/corr
    g=torch.exp(-.5*k*k);g=g/g.square().sum().sqrt()
    z=F.conv2d(F.pad(x,(3,3,3,3),'reflect'),(g[:,None]*g).expand(3,1,-1,-1),groups=3)
    x=(base+noise*z).clamp(0,255)
    x=F.interpolate(x,scale_factor=.5,mode='bicubic',align_corners=False,antialias=True)
    if mid_clip:x=x.clamp(0,255)
    k=(torch.arange(10,device=d)-4.5)/blur;g=torch.exp(-.5*k*k);g/=g.sum()
    p=F.conv2d(F.pad(x,(4,4,4,4),'reflect'),(g[:,None]*g).expand(3,1,-1,-1),groups=3,stride=2)[0,:,4:-4,4:-4]
    q=p.round()
    return np.array([q.mean().item(),q.std().item(),(q==0).float().mean().item(),(q==2).float().mean().item(),((q[:,:,1:]==2)&(q[:,:,:-1]==2)).float().mean().item(),(p[:,:,1:]-p.mean()).mul(p[:,:,:-1]-p.mean()).mean().item()/p.var().item()])
for s in [.42,.48,.54,.60,.65]:
    for n in [2.4,2.55,2.7]:
        print('sim',s,n,sim(0,s,n,.96).round(4),'gray sd',sim(40,s,n,.96)[1].round(3))
print('target')
a=R.targets()[0]
for left in range(0,420,60):
    q=a[4:47,left:left+80,0]
    print(left,[q.mean().round(3),q.std().round(3),(q==0).mean().round(4),(q==2).mean().round(4),((q[:,1:]==2)&(q[:,:-1]==2)).mean().round(4)])

