import numpy as np
import torch
import cv2
import resolve as R
import torch.nn.functional as F

cv2.setNumThreads(1)
np.set_printoptions(precision=2,linewidth=180,suppress=True)
x=torch.arange(8,device='cuda')
D=torch.cos(torch.pi/8*(x+.5)*x[:,None])*.5
D[0]/=np.sqrt(2)

def estimate(im):
    a=R.to_t(im)*255
    y=(a*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
    cb=(a[2]-y)*.564+128
    cr=(a[0]-y)*.713+128
    h,w=im.shape[:2]
    z=torch.stack([cb,cr])[:,:h//2*2,:w//2*2]
    c=F.avg_pool2d(z,2)
    # Invert the separable 1/8, 3/4, 1/8 smoothing remaining after pair averaging.
    fh,fw=[torch.fft.fftfreq(n,device='cuda') for n in c.shape[-2:]]
    kern=(.75+.25*torch.cos(2*np.pi*fh))[:,None]*(.75+.25*torch.cos(2*np.pi*fw))
    c=torch.fft.ifft2(torch.fft.fft2(c)/kern).real
    H,W=h//16,w//16
    def dct(z):
        return D@(z.unfold(-2,8,8).unfold(-2,8,8)-128)@D.T
    co=dct(y[:16*H,:16*W])
    cc=dct(c[:,:8*H,:8*W]).permute(1,2,0,3,4)
    # Screen using only DCs of neighboring luminance blocks inside a 48x48 window.
    dc=co[:,:,0,0]/8+128
    mu=F.avg_pool2d(dc[None,None],6,2)[0,0]
    var=(F.avg_pool2d(dc[None,None]**2,6,2)[0,0]-mu**2).clamp_min(0)
    local=F.avg_pool2d(a[None],16,16)[0,:,1:-1,1:-1]
    good=(local.min(0).values>12)&(local.max(0).values<242)
    lum=co.reshape(H,2,W,2,8,8).permute(0,2,1,3,4,5)[1:-1,1:-1]
    chroma=cc[1:-1,1:-1]
    results=[]
    for level in [1.5,3,6,15]:
        use=(var.sqrt()<level)&good
        if not use.any():
            results.append(np.zeros(17))
            continue
        ll=lum[use].reshape(-1,8,8)
        csel=chroma[use].reshape(-1,8,8)
        def stats(a,coords):
            return [float((a[:,u,v].abs()>q*.5).float().mean()) for u,v,q in coords]
        coords=[(1,0,9),(0,1,9),(2,0,11),(0,2,8),(1,1,9),(2,1,10),(1,2,11),(2,2,12),(3,1,13),(1,3,15)]
        color=[(1,0,14),(0,1,14),(1,1,16),(2,0,19),(0,2,19)]
        results.append(np.array([float(use.sum()),float(mu[use].mean()),*stats(ll,coords),*stats(csel,color)]))
    return np.array(results)

def emit(name,ims):
    r=np.array([estimate(im) for im in ims])
    print(name,'pooled',np.around((r*r[:,:,:1]).sum(0)/r[:,:,:1].sum(0).clip(1),3),flush=True)
    if name=='targets':
        print('counts',r[:,:,0].astype(int),'individual with DC std <3',r[:,1,:])

def codec(im,sl,sc):
    z=R.to_t(im)*255
    z+=torch.randn_like(z)*sc+torch.randn_like(z[:1])*sl
    a=R.to_img(z/255)
    _,buf=cv2.imencode('.jpg',a[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,61])
    return cv2.imdecode(buf,cv2.IMREAD_COLOR)[:,:,::-1]

torch.manual_seed(123)
emit('targets',R.targets())
b=[R.bicubic(i) for i in R.fit_hr(30)]
for sl,sc in ((0,0),(0,6),(0,7.5),(0,9),(5,0),(4,4)):
    emit((sl,sc),[codec(im,sl,sc) for im in b])
