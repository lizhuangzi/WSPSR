import torch
import numpy as np
import torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def mosaic(x):
    k=torch.tensor([[1,2,1],[2,4,2],[1,2,1]],device='cuda').float()/4
    g=torch.tensor([[0,1,0],[1,4,1],[0,1,0]],device='cuda').float()/4
    raw=x.clone()
    raw[0,1::2]=0;raw[0,:,1::2]=0
    raw[2,::2]=0;raw[2,:,::2]=0
    raw[1,::2,::2]=0;raw[1,1::2,1::2]=0
    return F.conv2d(F.pad(raw[None],(1,1,1,1),mode='reflect'),torch.stack([k,g,k])[:,None],groups=3)[0]
def analyze(ds):
    prof=R.profile(ds)
    keys=list(prof)
    print('profile',np.round([np.mean(prof[k]) for k in keys[:16]],3),flush=True)
    counts=torch.zeros((3,256),device='cuda')
    E=[]; mids=[]
    for a in ds:
        x=R.to_t(a)*255
        recon=mosaic(x)[:,2:-2,2:-2]; actual=x[:,2:-2,2:-2]
        stats=[]
        for chan,y,x0 in [(0,0,0),(1,0,1),(2,1,1)]:
            v=x[chan,y::2,x0::2]
            counts[chan]+=torch.bincount(v.flatten().round().long(),minlength=256)
            left=x[chan,y::2,x0:-2:2];right=x[chan,y::2,x0+2::2]
            mid=x[chan,y::2,x0+1:x.shape[2]-1+x0:2][:,:left.shape[1]]
            if chan!=1:
                pred=(left+right)/2
                mask=(left-right).abs()>25
                diff=(mid-pred)[mask]; z=((left-right)**2/(8*(pred+1)))[mask]
                stats.append([float(diff.mean()),float(diff.abs().mean()),float((z@diff)/(z@z)),float((diff>.51).float().mean()),float((diff<-.51).float().mean())])
        E.append([float((recon-actual).abs().mean()),float((recon-actual).abs().amax())])
        mids.append(stats)
    print('reconstruction mean, max',np.mean(E,0),'nonlinear',np.nanmean(mids,0))
    print('raw missing',[torch.where(c==0)[0].tolist() for c in counts],flush=True)
def main():
    analyze(R.targets())
    hrs=[np.ascontiguousarray(a[:a.shape[0]//8*8,:a.shape[1]//8*8]) for a in R.fit_hr(20)]
    for method in ['cubic','box','linear','point','gauss']:
        ds=[]
        for a in hrs:
            x=R.to_t(a)
            if method=='cubic': yy=R.to_t(R.bicubic(a))
            elif method=='box': yy=F.avg_pool2d(x,4)
            elif method=='linear': yy=F.interpolate(x[None],scale_factor=.25,mode='bilinear',align_corners=False)[0]
            elif method=='point': yy=x[:,2::4,2::4]
            else:
                p=torch.arange(-8,9,device='cuda')/2.4
                k=torch.softmax(-p**2/2,0)
                z=F.conv2d(F.pad(x[None],(8,8,8,8),mode='reflect'),(k[:,None]*k[None,:]).expand(3,1,17,17),groups=3)
                yy=F.interpolate(z,scale_factor=.25,mode='bilinear',align_corners=False)[0]
            ds.append(R.to_img(mosaic(yy)))
        print(method)
        analyze(ds)
if __name__=='__main__':main()
