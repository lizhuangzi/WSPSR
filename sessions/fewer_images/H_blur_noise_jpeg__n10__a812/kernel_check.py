import cv2
import numpy as np
import torch
import resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=170)
cv2.setNumThreads(1)


def measure(im):
    x=R.to_t(im)*255
    y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
    p=y.unfold(0,64,32).unfold(1,64,32).reshape(-1,64,64)
    win=torch.hann_window(64,device='cuda')
    spec=torch.fft.fft2((p-p.mean((-1,-2),keepdim=True))*win[:,None]*win).abs().square()/win.square().sum()**2
    f=torch.fft.fftfreq(64,device='cuda')
    fy,fx=torch.meshgrid(f,f,indexing='ij')
    r=(fx.square()+fy.square()).sqrt()
    angle=torch.atan2(fy,fx)
    mid=spec[:,(r>.12)&(r<.23)].mean(1)
    vec=[]
    for mask in ((mid>80)&(mid<350),(mid>350)&(mid<1500),(mid>1500)):
        spec1=spec[mask]
        if len(spec1)<5:
            vec.extend([np.nan]*6)
            continue
        rel=[]
        for theta in (0,np.pi/4,np.pi/2,3*np.pi/4):
            sect=(angle-theta).cos().abs()>np.cos(np.pi/8)
            pwr=torch.stack([spec1[:,sect&(r>=lo)&(r<hi)].mean(1) for lo,hi in ((.12,.23),(.26,.34),(.39,.49))],1)
            rel.append(torch.log10(pwr[:,1:]/pwr[:,:1]).median(0).values)
        rel=torch.stack(rel)
        vec.extend(torch.cat([rel.mean(0),rel[0]-rel[2],rel[1]-rel[3]]).tolist())
    return np.array(vec)


def sim(h,sx,sy,sig):
    if sx>0:
        h=cv2.GaussianBlur(h,(0,0),sigmaX=sx,sigmaY=sy)
    x=R.to_t(R.bicubic(h))*255
    torch.manual_seed(714)
    x+=sig*torch.randn_like(x)
    a=R.to_img(x/255)
    _,j=cv2.imencode('.jpg',a[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,61])
    return cv2.imdecode(j,1)[:,:,::-1]


t=R.targets()
h=R.fit_hr(40)
target=np.array([measure(im) for im in t])
profile=R.profile(t)
print('target by texture',np.nanmean(target,0).reshape(3,-1))
for sx,sy,s in ((0,0,0),(0,0,7),(.6,1.4,7),(1,2,7),(1.6,2.4,7)):
    images=[sim(i,sx,sy,s) for i in h]
    model=np.array([measure(im) for im in images])
    print('sigma',sx,sy,s,'directional statistics',np.nanmean(model,0).reshape(3,-1))
    err=np.nanmean(model,0)-np.nanmean(target,0)
    se=(np.nanvar(model,0,ddof=1)/np.isfinite(model).sum(0)+np.nanvar(target,0,ddof=1)/np.isfinite(target).sum(0))**.5
    print('z',(err/se).reshape(3,-1))
    p=R.profile(images)
    z={k:(p[k].mean()-v.mean())/(p[k].var(ddof=1)/len(h)+v.var(ddof=1)/len(t))**.5 for k,v in profile.items()}
    print('profile mean |z|',np.mean(np.abs(list(z.values()))),'z',[(k,round(v,2)) for k,v in z.items()],flush=True)
