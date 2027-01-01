import numpy as np, torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

def edge_table(img):
    a=R.to_t(img)
    a=(a*a.new_tensor([.299,.587,.114])[:,None,None]).sum(0)[None,None]
    dx=F.conv2d(a,a.new_tensor([[-1,0,1],[-2,0,2],[-1,0,1]])[None,None]/8,padding=1)
    dy=F.conv2d(a,a.new_tensor([[-1,-2,-1],[0,0,0],[1,2,1]])[None,None]/8,padding=1)
    g=(dx**2+dy**2).sqrt()
    pos=(g==F.max_pool2d(g,5,1,2)) & (g>.022)
    pos[:,:,:6]=False;pos[:,:,-6:]=False;pos[:,:,:,:6]=False;pos[:,:,:,-6:]=False
    v,u=pos[0,0].nonzero().T
    if not len(v):return torch.empty(0,7)
    r=torch.arange(-5,6,device='cuda')
    yy,xx=torch.meshgrid(r,r,indexing='ij')
    yy,xx=yy.flatten(),xx.flatten()
    results=[]
    # Fit a straight edge with unknown plateaus, angle, center, and width to real samples.
    for start in range(0,len(v),192):
        rows,cols=v[start:start+192],u[start:start+192]
        p=a[0,0,rows[:,None]+yy,cols[:,None]+xx]
        theta=torch.atan2(dy[0,0,rows,cols],dx[0,0,rows,cols])
        ang=theta[:,None]+r[None,:]*.045
        d=xx*ang.cos()[:,:,None]+yy*ang.sin()[:,:,None]
        low=(p[:,None,:]*(d<-3.1)).sum(2)/(d<-3.1).sum(2)
        high=(p[:,None,:]*(d>3.1)).sum(2)/(d>3.1).sum(2)
        en=(p[:,None,:]-low[:,:,None])/(high-low).clamp_min(.01)[:,:,None]
        best=p.new_full((len(rows),),1e3)
        chosen=p.new_zeros(len(rows),7)
        centers=torch.arange(-.9,.91,.15,device='cuda')
        for width in [.25,.35,.45,.55,.65,.75,.85,.95,1.05,1.15,1.3,1.5]:
            pred=.5+.5*torch.erf((d[:,:,None,:]-centers[None,None,:,None])/(1.4142*width))
            err=(en[:,:,None,:]-pred).square().mean(3)
            err,idx=err.flatten(1).min(1)
            improved=err<best
            k=idx//len(centers)
            ix=torch.arange(len(k),device='cuda')
            residual=en[ix,k]-pred[ix,k,idx%len(centers)]
            mid=d[ix,k]-centers[idx%len(centers),None]
            oscill=((residual*(mid>1)*(mid<2.3)).sum(1)/((mid>1)&(mid<2.3)).sum(1).clamp_min(1) -
                    (residual*(mid< -1)*(mid>-2.3)).sum(1)/((mid< -1)&(mid>-2.3)).sum(1).clamp_min(1))
            z=torch.stack([ang[ix,k]*180/np.pi,err,high[ix,k]-low[ix,k],idx.new_full(idx.shape,width,dtype=torch.float32),oscill,low[ix,k],high[ix,k]],1)
            chosen=torch.where(improved[:,None],z,chosen);best=torch.minimum(best,err)
        results.append(chosen)
    return torch.cat(results).cpu()

def summarize(imgs):
    vals=torch.cat([edge_table(im) for im in imgs])
    for d in range(0,180,15):
        z=vals[((vals[:,0]-d+90)%180-90).abs()<10]
        z=z[(z[:,1]<.0020)&(z[:,2]>.07)]
        if len(z)>4:
            print(d,len(z),'width',torch.quantile(z[:,3],torch.tensor([.1,.25,.5,.75])).numpy().round(3),'ring',round(float(z[:,4].median()),3))
for name,ims in [('source',R.targets()),('cubic',[R.bicubic(h) for h in R.fit_hr(25)]),('model',[degrade(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr(25)])]:
    print(name,flush=True);summarize(ims)
