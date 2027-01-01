import cv2
import numpy as np
import torch
import resolve as R
np.set_printoptions(linewidth=160,precision=2,suppress=True)
torch.set_num_threads(1)
cv2.setNumThreads(1)
q=np.array([[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],[14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],[18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],[49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]])
q=torch.tensor((78*q+50)//100,device='cuda').float()
x=torch.arange(8,device='cuda')
D=torch.cos(torch.pi/8*(x+.5)*x[:,None])*.5
D[0]/=np.sqrt(2)
F=torch.nn.functional
def measure(im):
    a=R.to_t(im)*255
    y=(a*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
    z=y.unfold(0,8,8).unfold(1,8,8)
    co=D@(z-128)@D.T
    k=(co/q).round()
    m=z.mean((2,3))
    # Select on the surrounding blocks; use the center only for the measurement.
    variation=F.avg_pool2d(m[None,None]**2,5,1)-F.avg_pool2d(m[None,None],5,1)**2
    block_energy=((q*k)[...,1:,1:]**2).sum((-1,-2))/64
    neigh=(F.avg_pool2d(block_energy[None,None],5,1)*25-block_energy[2:-2,2:-2])/24
    criterion=(variation[0,0]+neigh[0,0]*3).clamp_min(0).sqrt()
    m=m[2:-2,2:-2]
    valid=(m>8)&(m<247)
    sel=valid & (criterion<=torch.quantile(criterion[valid],.05))
    co=co[2:-2,2:-2][sel]
    k=k[2:-2,2:-2][sel]
    coords=[(0,1),(1,0),(0,2),(2,0),(1,1),(1,2),(2,1),(2,2),(3,0),(0,3),(3,1),(1,3)]
    nonzero=torch.stack([(k[:,i,j]!=0).float().mean() for i,j in coords])
    rem=(co-k*q).abs()
    return np.array([float(criterion[sel].median()),float(m[sel].median()),float(rem[:,:,2:].median()),*nonzero.tolist()])

def encode(im,sig):
    x=R.to_t(im)*255
    if sig:
        x+=sig*torch.randn_like(x)
    a=R.to_img(x/255)
    _,buf=cv2.imencode('.jpg',a[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,61])
    return cv2.imdecode(buf,cv2.IMREAD_COLOR)[:,:,::-1]

torch.manual_seed(99)
t=R.targets()
b=[R.bicubic(im) for im in R.fit_hr(30)]
for name,g in [('target',t)]+[(str(s),[encode(im,s) for im in b]) for s in (0,2,4,6,8,10)]:
    rows=np.array([measure(im) for im in g])
    print(name,'median',np.median(rows,0),'lowest',rows[rows[:,0].argsort()[:4]].mean(0),flush=True)
    if name=='target':
        print(rows)
