import numpy as np, torch, cv2
import resolve as R
from degrade import degrade
from math import erf, sqrt, pi
from statistics import NormalDist
np.set_printoptions(precision=2,suppress=True,linewidth=150)
x=R.to_t(R.targets()[0])*255
dev=x.device
D=torch.cos(torch.pi/8*(torch.arange(8.,device=dev)[None]+.5)*torch.arange(8.,device=dev)[:,None])*.5
D[0]/=np.sqrt(2)
Q0=np.array([[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],[14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],[18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],[49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]])
def block(v): return v.unfold(-2,8,8).unfold(-2,8,8)
def measure(x):
 y=x[0]*.299+x[1]*.587+x[2]*.114
 b=block(y)
 f=D@(b-128)@D.T
 valid=(block(x.min(0).values).amin((-2,-1))>2)&(block(x.max(0).values).amax((-2,-1))<253)
 # score AC across unclipped blocks, omit zeros
 fits=[]
 for q in range(35,91):
    Q=torch.tensor(np.floor((Q0*(2*(100-q) if q>=50 else 5000/q)+50)/100).clip(1),device=dev)
    z=f[valid]
    m=z.abs()>5
    fits.append(float((((z/Q*2*pi).cos()*m).sum(0)/(m.sum(0)+1e-8))[m.sum(0)>8].mean()))
 print('quality score top',[(i+35,round(fits[i],3)) for i in np.argsort(fits)[::-1][:5]])
 yy,xx=torch.meshgrid(torch.arange(b.shape[0],device=dev)*8,torch.arange(b.shape[1],device=dev)*8,indexing='ij')
 sky=(yy<48)|((xx<16)&(yy>145)&(yy<310))|((xx>480)&(yy>144)&(yy<296))
 for label,sel in [('sky',sky),('sky top',yy<32),('all',yy>=0)]:
    v=f[sel]
    print(label,'N',len(v),'dc sd',float(v[:,0,0].std()),'AC stats')
    Q=torch.tensor(np.rint(Q0*.78).clip(1),device=dev)
    nz=(v.abs()>Q*.5).float().mean(0).cpu().numpy()
    s=np.zeros((8,8))
    for r in range(8):
     for c in range(8):
      frac=nz[r,c]
      if .001<frac<.99: s[r,c]=float(Q[r,c])/(2*NormalDist().inv_cdf(1-frac/2))
    print('equiv Gaussian sigma pre-quant',s[:6,:6])
measure(x)
# saturation of imaged sky diagonally through natural gradient
for r,c in [(5,210),(5,20),(36,224),(200,4),(290,4),(170,486),(276,480)]:
 p=x[:,r:r+16,c:c+16]
 print('sky mean/std',r,c,p.mean((1,2)).cpu().numpy(),p.std((1,2)).cpu().numpy())
t=R.targets()[0]
prof=R.profile([degrade(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr(24)])
for k,v in R.profile([t]).items(): print(k,round(v[0],2),np.quantile(prof[k],[.1,.5,.9]))
# Luma gradient and periodicity in generic models' flat patches vs source
def flat(a):
 x=R.to_t(a)*255
 y=x[0]*.299+x[1]*.587+x[2]*.114
 f=D@(block(y)-128)@D.T
 # classify smoothness by low-frequency neighbourhood range, independent of high frequencies
 dc=f[:,:,0,0]/8
 ran=(torch.nn.functional.max_pool2d(dc[None,None],3,1)+torch.nn.functional.max_pool2d(-dc[None,None],3,1))[0,0]
 f=f[1:-1,1:-1][(ran<6)&(dc[1:-1,1:-1]>10)&(dc[1:-1,1:-1]<235)]
 if len(f)<4: return None
 return len(f),[(float((f[:,i,j].abs()>Q0[i,j]*.78/2).float().mean())) for i,j in [(0,1),(1,0),(1,1),(2,0),(0,2),(0,3),(3,0),(2,2)]]
print('flat target',flat(t))
for i,h in enumerate(R.fit_hr(30)):
 a=flat(degrade(h[:h.shape[0]//8*8,:h.shape[1]//8*8]))
 if a is not None and a[0]>25: print('flat generic',i,a[0],np.round(a[1],3))
