import torch, numpy as np
import torch.nn.functional as F
import resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True)
def kernel(typ):
 v=torch.arange(20,device='cuda')-9.5
 y,x=torch.meshgrid(v,v,indexing='ij')
 phi=.314
 u=x*np.cos(phi)+y*np.sin(phi);w=y*np.cos(phi)-x*np.sin(phi)
 if typ[0]=='g':
    sx,sy=typ[1:];k=torch.exp(-.5*((u/sx)**2+(w/sy)**2))
 else:
    def cub(z):
        a=(z/4).abs()
        return torch.where(a<1,(1.5*a-2.5)*a*a+1,torch.where(a<2,((-.5*a+2.5)*a-4)*a+2,0.))
    k=cub(y)*cub(x)
    if typ[0]=='cb':
        # HR prefilter across the major axis
        t=torch.arange(-5,6,device='cuda');yy,xx=torch.meshgrid(t,t,indexing='ij')
        ga=torch.exp(-.5*(((xx*np.cos(phi)+yy*np.sin(phi))/1.55)**2+((yy*np.cos(phi)-xx*np.sin(phi))/.65)**2))
        k=F.conv2d(k[None,None],(ga/ga.sum())[None,None],padding=5)[0,0]
 return (k/k.sum())[None,None].contiguous()
def check(a,typ):
 k=kernel(typ);z=a.reshape(-1,1,*a.shape[-2:]);h=F.interpolate(z,scale_factor=4,mode='bilinear',align_corners=False)
 last=h.clone()
 for i in range(180):
    lo=F.conv2d(h,k,stride=4,padding=8)
    e=lo-z
    e[:,:,:3]=0;e[:,:,-3:]=0;e[:,:,:,:3]=0;e[:,:,:,-3:]=0
    g=F.conv_transpose2d(e,k,stride=4,padding=8)
    new=(h-14*g).clamp(0,255)
    h=new+(i/(i+3))*(new-last); last=new
 err=((F.conv2d(last,k,stride=4,padding=8)-z)[:,:,4:-4,4:-4]).abs().flatten()
 tail=torch.topk(err,500).values
 return np.round([float(err.square().mean().sqrt()),float((err>1).float().mean()*100),float(tail.mean()),float(err.max())],3)
def main():
 t=R.to_t(R.targets()[0])*255
 p=torch.stack([t[:,i:i+80,j:j+80] for i,j in [(64,9),(58,207),(112,324),(203,52),(226,210)]])
 h=R.fit_hr(1)[0][200:1160,200:1480]
 model=R.to_t(degrade(h))*255
 b=R.to_t(R.bicubic(h))*255
 for typ in [('g',2.25,1.68),('g',2.5,1.9),('g',2,1.5),('g',1.8,1.3),('cb',),('c',)]:
    print(typ,'target',check(p,typ),'model',check(model[None,:,65:145,80:160],typ),'ordinary',check(b[None,:,65:145,80:160],typ),flush=True)
if __name__=='__main__': main()

