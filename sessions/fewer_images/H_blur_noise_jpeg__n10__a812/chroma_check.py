import cv2
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

cv2.setNumThreads(1)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
xx=torch.arange(8,device='cuda')
D=torch.cos(torch.pi/8*(xx+.5)*xx[:,None])*.5
D[0]/=np.sqrt(2)
tab=np.array([[17,18,24,47,99,99,99,99],[18,21,26,66,99,99,99,99],[24,26,56,99,99,99,99,99],[47,66,99,99,99,99,99,99]]+[[99]*8]*4)
q=torch.tensor((78*tab+50)//100,device='cuda')

def inspect(im):
    x=R.to_t(im)*255
    y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
    cc=torch.stack([.564*(x[2]-y),.713*(x[0]-y)])
    valid=(x.amin(0)>3)&(x.amax(0)<252)
    vals=[]
    for sy,sx in ((1,1),(1,2),(2,1),(2,2)):
        h,w=cc.shape[-2:]
        h,w=h//(8*sy)*8*sy,w//(8*sx)*8*sx
        c=F.avg_pool2d(cc[:,:h,:w],(sy,sx))
        fy,fx=[torch.fft.fftfreq(n,device='cuda') for n in c.shape[-2:]]
        ky=.75+.25*torch.cos(2*np.pi*fy) if sy==2 else torch.ones_like(fy)
        kx=.75+.25*torch.cos(2*np.pi*fx) if sx==2 else torch.ones_like(fx)
        c=torch.fft.ifft2(torch.fft.fft2(c)/(ky[:,None]*kx)).real
        up=F.interpolate(c[None],scale_factor=(sy,sx),mode='bilinear',align_corners=False)[0]
        dif=(up-cc[:,:h,:w])[:,4:-4,4:-4][:,valid[4:h-4,4:w-4]]
        err=dif.square().mean().sqrt()
        coeff=D@c.unfold(1,8,8).unfold(2,8,8)@D.T
        ok=F.avg_pool2d(valid[:h,:w].float()[None,None],(8*sy,8*sx))[0,0]>.99
        u=(coeff/q)[:,1:-1,1:-1,:4,:4][:,ok[1:-1,1:-1]].flatten(0,1)
        sel=u.abs()>.55
        jitter=((u-u.round()).abs()*sel).sum()/sel.sum()
        vals.append([float(err),float(jitter)])
    return vals

for name,group in [('target',R.targets()),('model',[degrade(np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])) for h in R.fit_hr(20)])]:
    vals=np.array([inspect(im) for im in group])
    print(name,'[subspace RMS, DCT lattice error], 444 / horizontal / vertical / 420',np.nanmean(vals,0))
    print('per scene 420',vals[:10,-1])
