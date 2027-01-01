import numpy as np, torch, resolve as R
import torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=180)
x=R.to_t(R.targets()[0])*255
def noises(x):
    r=x[0].round()
    q=F.max_pool2d(r[None,None],13,1,6)[0,0]<4
    s=F.avg_pool2d(F.pad(r[None,None],(5,5,5,5),mode='replicate'),11,1)[0,0]
    q &= (s>=.95)&(s<=1.18)
    q[:8]=False;q[-8:]=False;q[:,:8]=False;q[:,-8:]=False
    h=r-s
    return np.round([float((h*h.roll((dy,dx),(0,1)))[q].mean()) for dy,dx in [(0,0),(0,1),(1,0),(1,1),(1,-1),(1,2)]],4)
print('target red floor',noises(x))
black=np.zeros((1024,2048,3),np.uint8)
print('simulated red floor',noises(R.to_t(degrade(black))*255))
# Signal power ratios independent of native scene brightness, symmetric/asymmetric directions.
def fn(im):
    y=(R.to_t(im)*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
    n=32
    q=y.unfold(0,n,16).unfold(1,n,16).flatten(0,1)
    q=q[q.std((1,2))>.035]
    win=torch.hann_window(n,device='cuda')
    p=torch.fft.fft2((q-q.mean((1,2),keepdim=True))*win[:,None]*win[None,:]).abs().square()
    f=torch.fft.fftfreq(n,device='cuda')
    fy,fx=torch.meshgrid(f,f,indexing='ij')
    r=(fx**2+fy**2).sqrt()
    u=(fx+fy).abs();v=(fx-fy).abs()
    sign=(fx*fy>0)
    out=[]
    for lo in [.15,.225,.3,.375,.45,.525,.6]:
        m=(r>=lo)&(r<lo+.075)&(torch.minimum(u,v)<.4*r)
        a=p[:,m&sign].mean(1);b=p[:,m&~sign].mean(1)
        out.append(float(((a+1e-12)/(b+1e-12)).log10().median()))
    return np.array(out)
print('target directional contrast',fn(R.targets()[0]))
hs=R.fit_hr(24)
d=[];b=[]
for h in hs:
    h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
    for a in [h,np.ascontiguousarray(h[:,::-1])]:
        d.append(fn(degrade(a)))
        b.append(fn(R.bicubic(a)))
print('model',np.percentile(d,[10,50,90],axis=0))
print('bicubic',np.percentile(b,[10,50,90],axis=0))
# Block grid: compare horizontal and vertical alternating squared responses in four scene strata.
for k,c in enumerate(x):
    for s in range(2):
        z=c if s==0 else c.T
        d=z[:,1:]-z[:,:-1]; g=d[:,:-1]+d[:,1:]
        ener=(d[:,:-1].square()+d[:,1:].square())
        print('block phases',k,s,end=' ')
        for lo,hi in [(0,1.5),(1.5,5),(5,20),(20,100),(100,1000)]:
            a,b=d[:,:-1:2],d[:,1::2]
            b=b[:,:a.shape[1]]
            ma=(a.abs()+b.abs()>=lo)&(a.abs()+b.abs()<hi)
            print(round(float((a[ma].square().mean()/b[ma].square().mean()+1e-6).log10()),3),end=' ')
        print()

