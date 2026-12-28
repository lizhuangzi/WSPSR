import cv2,numpy as np,torch
import resolve as R
from pilot_model import degrade
from edges import edge_stats
from optics import analyze
def f(h,sx,sy):
    h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
    if sy: h=cv2.GaussianBlur(h,(0,0),sx,sigmaY=sy,borderType=cv2.BORDER_REFLECT)
    lr=R.to_t(R.bicubic(h))*255
    rng=torch.Generator(device='cuda').manual_seed(61)
    lr+=torch.randn(lr.shape,generator=rng,device='cuda')*7
    a=R.to_img(lr/255)
    return cv2.imdecode(cv2.imencode('.jpg',a[...,::-1],[1,61])[1],1)[...,::-1].copy()
def summary(ims):
    a=np.stack([analyze(x) for x in ims]);a-=a[:,:,:1].copy()
    iso=a.mean(1)
    anis=(a*np.cos(np.arange(8)*np.pi/4)[None,:,None]).mean(1)
    e=[edge_stats(x) for x in ims]
    edge=np.stack([np.quantile(np.concatenate([v[j] for v in e]),[.05,.15,.3]) for j in range(3)])
    # Compare attenuation above 0.36 cycles per LR pixel with midband level
    v=np.stack([iso[:,-2:].mean(1)-iso[:,2],anis[:,-2:].mean(1)-anis[:,2]],1)
    return v.mean(0),v.std(0)/len(v)**.5,edge
t,st,et=summary(R.targets())
print('target',t,st,et,flush=True)
for sx,sy in [(0,0),(.5,1.1),(.75,1.5),(1.2,2.),(1.6,2.4),(2.0,2.0)]:
    m,sm,em=summary([f(a,sx,sy) for a in R.fit_hr(32)])
    print('Gaussian HR sigma',sx,sy,'high/mid isotropic, directional model minus target',m-t,'z',(m-t)/np.sqrt(sm**2+st**2),'edge widths',em,flush=True)
