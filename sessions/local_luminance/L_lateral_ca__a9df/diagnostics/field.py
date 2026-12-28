import resolve as R
import torch, numpy as np
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=200)
def fields(im,verbose=False):
    x=R.to_t(im)*255
    p=48
    h,w=x.shape[1:]
    yy=torch.linspace(p//2,h-p//2,8,device='cuda')
    xx=torch.linspace(p//2,w-p//2,8,device='cuda')
    patch=torch.stack([x[:,int(y)-p//2:int(y)+p//2,int(z)-p//2:int(z)+p//2] for y in yy for z in xx])
    win=torch.hann_window(p,device='cuda')[:,None]*torch.hann_window(p,device='cuda')
    f=torch.fft.fft2((patch-F.avg_pool2d(F.pad(patch,(2,2,2,2),'reflect'),5,1))*win)
    u=torch.fft.fftfreq(p,device='cuda')
    weight=((u[:,None].square()+u.square())<.48**2).float()
    xy=torch.cartesian_prod(yy,xx)
    design=torch.cat([torch.ones_like(xy[:,:1]),xy-torch.tensor([h/2,w/2],device='cuda')],1)
    for c in [0,2]:
        cross=f[:,c]*f[:,1].conj()
        corr=torch.fft.fftshift(torch.fft.ifft2(cross/(cross.abs()+.0001*cross.abs().amax((1,2),keepdim=True)+1.e-6)*weight).real,dim=(-2,-1))
        d=corr[:,p//2-8:p//2+9,p//2-8:p//2+9]
        peaks=d.flatten(1).argmax(1); y=peaks//17+p//2-8; z=peaks%17+p//2-8
        idx=torch.arange(len(y),device='cuda'); m=corr[idx,y,z]
        def sub(a,b):
            return .5*(a-b)/(a+b-2*m-1.e-7)
        offset=torch.stack([y-p//2+sub(corr[idx,y-1,z],corr[idx,y+1,z]),z-p//2+sub(corr[idx,y,z-1],corr[idx,y,z+1])],1)
        keep=m>.15
        for k in range(3):
            coef=torch.linalg.lstsq(design[keep],offset[keep]).solution
            resid=(offset-design@coef).norm(dim=1)
            keep=(m>.15)&(resid<max(.45,2*float(resid[m>.15].median())))
        if verbose:
            print('c',c,'dy',offset[:,0].reshape(8,8).cpu().numpy(),'dx',offset[:,1].reshape(8,8).cpu().numpy())
        print('c',c,'center & affine*100',np.round((coef*torch.tensor([[1],[100],[100]],device='cuda')).cpu().numpy().T,2).tolist(),'err',round(float(resid.median()),2),end=' ')
    print()
for i,a in enumerate(R.targets()):
    print(i,end=' ');fields(a,i==3)

