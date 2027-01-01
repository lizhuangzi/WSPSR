import torch, numpy as np, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=160)
x=(R.to_t(R.targets()[0])*255).round()
# Compare successive scan lines within the same dark-sky columns. A high-pass along
# the boundary makes the result insensitive to slow scene gradients.
def stats(x,side):
 if side=='left':x=x.transpose(1,2)
 if side=='right':x=x.flip([2]).transpose(1,2)
 if side=='bottom':x=x.flip([1])
 x=x[:,:10,8:-8]
 valid=F.max_pool1d(x[:1].amax(1,keepdim=True),7,1,3)[0,0]<4
 d=x[:,:,2:]+x[:,:,:-2]-2*x[:,:,1:-1]
 sel=valid[1:-1]
 if sel.sum()<20:return
 q=(d[:,:,sel]**2).mean(2)
 # Difference energy per column, then a block bootstrap of boundary/interior ratio.
 print(side,int(sel.sum()),'HP E relative to inner lines',np.round((q/q[:,2:].mean(1,keepdim=True)).cpu().numpy(),2))
 dif=(d[:,0,:].square()-d[:,2:8,:].square().mean(1))[:,sel]
 blocks=dif[:,:len(dif[0])//15*15].reshape(3,-1,15).mean(2)
 print('excess/se',np.round((blocks.mean(1)/blocks.std(1)*blocks.shape[1]**.5).cpu().numpy(),2))
for side in ['top','left','right','bottom']:stats(x,side)
# Monte Carlo boundary handling with known latent noises. Pool independent replicated trials.
# 1D projected noise correlation of squared and clipped white noise on a 2D HR field.
def simulate(center,base,border):
 y,x=torch.meshgrid(torch.arange(-12,15,device='cuda'),torch.arange(-12,15,device='cuda'),indexing='ij')
 def weights(x,y):
    if base=='area':
        kx=(2.5-(x-center).abs()).clamp(0,1)
        ky=(2.5-(y-center).abs()).clamp(0,1)
        return kx*ky
    if base=='cubic':
        def w(x):
            z=(x-center).abs()/4
            return torch.where(z<1,1.5*z**3-2.5*z**2+1,torch.where(z<2,-.5*z**3+2.5*z**2-4*z+2,0))
        return w(x)*w(y)
    return torch.exp(-.5*((x-center).square()+(y-center).square())/1.25**2)
 k=weights(x,y)*.7+weights(x-5,y-3)*.3
 k=(k/k.sum())[None,None]
 z=(torch.randn(48,1,96,1024,device='cuda')*2.8).clamp(0,255)
 z=F.conv2d(F.pad(z,(12,11,12,11),mode=border),k,stride=4).round()
 d=z[:,:,:,2:]+z[:,:,:,:-2]-2*z[:,:,:,1:-1]
 e=d.square().mean((0,1,3))
 d=z[:,:,2:,:]+z[:,:,:-2,:]-2*z[:,:,1:-1,:]
 v=d.square().mean((0,1,2))
 return np.round([float(e[0]/e[3:-3].mean()),float(e[-1]/e[3:-3].mean()),float(v[0]/v[3:-3].mean()),float(v[-1]/v[3:-3].mean())],2)
for bas in ['area','gauss','cubic']:
 for cen in [0,.5,1.,1.5]:
    print(bas,cen,*[simulate(cen,bas,bo) for bo in ['reflect','replicate']],flush=True)

