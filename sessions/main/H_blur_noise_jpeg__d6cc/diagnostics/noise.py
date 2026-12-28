import torch,numpy as np
import resolve as R
from pilot_model import degrade
import cv2
np.set_printoptions(precision=3,suppress=True,linewidth=170)
D=torch.cos(torch.pi*(torch.arange(8,device='cuda')+.5)[None,:]*torch.arange(8,device='cuda')[:,None]/8)*.5
D[0]/=2**.5
def stats(im):
    r,g,b=R.to_t(im)*255
    y=.299*r+.587*g+.114*b
    p=y.unfold(0,8,8).unfold(1,8,8)
    dc=p.mean((-2,-1)); ac=D@p@D.T
    mid=(dc>15)&(dc<235)
    # Low smoothness statistic independent of the AC coefficients measured.
    low=(ac[...,0,1].square()+ac[...,1,0].square()+ac[...,1,1].square()+ac[...,0,2].square()+ac[...,2,0].square()).sqrt()
    def metrics(mask):
        a=ac[mask]
        if len(a)==0:return np.full(7,np.nan)
        A=lambda i,j,b:(a[:,i,j].abs()>b).float().mean()
        return torch.stack([(a[:,1:,1:].abs().amax((1,2))<3).float().mean(),A(0,3,6),A(3,0,6),A(1,2,5),A(2,1,5),A(2,2,6),A(0,4,8)]).cpu().numpy()
    return np.r_[float((low[mid]<6).float().mean()),metrics(mid&(low<6)),metrics(mid&(low<18))]
def jpg(a):return cv2.imdecode(cv2.imencode('.jpg',np.ascontiguousarray(a[...,::-1]),[1,61])[1],1)[...,::-1].copy()
rng=np.random.RandomState(432)
def model(hr,noise,ay):
    h=hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8]
    if ay: h=cv2.GaussianBlur(h,(0,0),.7,sigmaY=ay)
    l=R.to_t(R.bicubic(h))*255
    if noise: l+=torch.randn_like(l)*noise
    return jpg(R.to_img(l/255))
ims=R.fit_hr(32)
for label,data in [('target',R.targets())]+[(f'n{n} sy{ay}',[model(h,n,ay) for h in ims]) for n,ay in [(0,0),(2,1.3),(4,1.3),(6,1.3),(8,1.3)]]:
    v=np.stack([stats(a) for a in data])
    print(label,'median',np.nanmedian(v,0),'mean',np.nanmean(v,0))
    if label in ('target','n0 sy0'):
        print('per image 5 quiet low frequencies',v[:,:8])
