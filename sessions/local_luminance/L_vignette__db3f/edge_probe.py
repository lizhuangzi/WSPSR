import cv2
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=140)
def bounds(t):
    rr=[]; vv=[]; ff=[]
    for im in t:
        c=R.to_t(im)*255
        _,h,w=c.shape
        y,x=torch.meshgrid(torch.arange(h,device='cuda')-(h-1)/2,torch.arange(w,device='cuda')-(w-1)/2,indexing='ij')
        s=(x*x+y*y)*4/(w*w+h*h)
        rr.append(s.flatten());vv.append(c.amax(0).flatten())
        ff.append(c.permute(1,2,0).reshape(-1,3))
    s=torch.cat(rr);v=torch.cat(vv);cs=torch.cat(ff)
    idx=(s*400).long().clamp(max=399)
    mx=v.new_zeros(400).scatter_reduce_(0,idx,v,reduce='amax')
    mid=(torch.arange(400,device='cuda')+.5)/400
    for a,b in [(.20,.04),(.20,.035),(.2,.03),(.2,.05),(.195,.04),(.19,.05)]:
        pred=255*(1-a*mid-b*mid**2)
        print(a,b,'top residuals',torch.stack([(mx-pred)[j:j+40].max() for j in range(0,400,40)]).cpu().numpy())
    # if the lens gain was applied after 8-bit quantization, bins with two integer preimages are overrepresented
    s=s[::7]; cs=cs[::7]
    top=[]
    for a in np.arange(.18,.222,.002):
        for b in np.arange(.015,.065,.0025):
            gain=(1-a*s-b*s*s)[:,None]
            mult=((cs+.5)/gain).floor()-((cs-.5)/gain).floor()
            top.append((float((mult-1/gain).mean()),a,b))
    print('lattice order test',sorted(top,reverse=True)[:7])
def edges(im):
    c=R.to_t(im)[None]*255
    y=(c*c.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
    h,w=y.shape[-2:]
    # Fit a monotone step to locally straight, near-axis-aligned edges, normalized by side plateaus
    vals=[]
    for z in [y,y.transpose(-1,-2)]:
        zz=z[0,0]; h,w=zz.shape
        ed=zz[:,1:]-zz[:,:-1]
        absed=ed.abs()
        mask=(absed>8)&(absed==F.max_pool2d(absed[None,None],(1,7),1,(0,3))[0,0])
        mask[:4]=False;mask[-4:]=False;mask[:,:7]=False;mask[:,-7:]=False
        iy,ix=torch.where(mask)
        p=zz[iy[:,None,None]+torch.arange(-3,4,device='cuda')[None,:,None],ix[:,None,None]+torch.arange(-6,8,device='cuda')[None,None,:]]
        a=p[:,:,:4].mean((1,2));b=p[:,:,-4:].mean((1,2))
        amp=(b-a).abs(); pp=(p-a[:,None,None])/(b-a)[:,None,None]
        valid=(amp>25)&(pp[:,:,:4].abs().amax((1,2))<.11)&((pp[:,:,-4:]-1).abs().amax((1,2))<.11)&(pp[:,:,5:9].std(1).amax(1)<.15)
        pp=pp[valid,3]
        if len(pp):
            span=pp[:,7]-pp[:,6]
            leak=torch.maximum(-pp.min(1).values,pp.max(1).values-1)
            vals.append(torch.stack([span,leak],1))
    return torch.cat(vals) if vals else y.new_empty((0,2))
def report(ims,label):
    vals=[edges(i) for i in ims]; v=torch.cat(vals)
    q=v.new_tensor([.25,.5,.75,.9,.95,.99])
    print(label,len(v),torch.quantile(v,q,dim=0).T.cpu().numpy())
    print(label,'image top-decile width',np.round([float(torch.quantile(e[:,0],.9)) for e in vals if len(e)>20],3))
def gaussian(h,s):
    return R.bicubic(cv2.GaussianBlur(h,(0,0),s))
if __name__=='__main__':
    t=R.targets()
    bounds(t)
    report(t,'source')
    hs=R.fit_hr(26)
    for sig in [0,1,1.5,2]:
        report([gaussian(h,sig) if sig else R.bicubic(h) for h in hs],'sigma '+str(sig))
