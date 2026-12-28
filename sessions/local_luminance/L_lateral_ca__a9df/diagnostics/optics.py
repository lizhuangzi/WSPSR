import resolve as R
import torch, numpy as np
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def inspect(images):
    vals=[];hrat=[];clip=[];meds=[]
    for a in images:
        x=R.to_t(a)*255; h,w=x.shape[1:]
        win=torch.hann_window(h,device='cuda')[:,None]*torch.hann_window(w,device='cuda')
        u=torch.fft.fftfreq(w,device='cuda');v=torch.fft.fftfreq(h,device='cuda')[:,None]; rad=(u*u+v*v).sqrt()
        p=torch.fft.fft2((x-x.mean((1,2),keepdim=True))*win).abs().square()
        spec=torch.stack([p[:,(rad>l)&(rad<=r)].mean(1) for l,r in [(.03,.08),(.08,.16),(.16,.24),(.24,.32),(.32,.40),(.40,.50),(.5,.71)]],1).log10()
        vals.append((spec-spec[:,:1]).cpu().numpy())
        # Green negative sidelobes and central peak sharpness across a step, restricted to almost axis-aligned high-contrast steps
        res=[]
        for t in [x[1],x[1].T]:
            sm=F.avg_pool2d(t[None,None],(5,1),stride=1)[0,0]
            lines=sm.unfold(1,12,1)
            diff=lines[...,1:]-lines[...,:-1]
            total=lines[...,-2:].mean(-1)-lines[...,:2].mean(-1)
            keep=(total.abs()>35)&(diff.abs().argmax(-1)==5)&((lines[...,0]-lines[...,2]).abs()<total.abs()*.09)&((lines[...,-1]-lines[...,-3]).abs()<total.abs()*.09)
            d=diff[keep]/total[keep][:,None]
            if len(d)>0:res.append(d)
        if res:
            d=torch.cat(res,0)
            hrat.append(torch.stack([torch.quantile(d[:,5],q) for q in [.5,.9,.99]]+[d[d[:,5]>=torch.quantile(d[:,5],.9),i].median() for i in range(2,9)]).cpu().numpy())
        flat=x[:,1:-1,1:-1]
        lo=F.max_pool2d(-x,5,1,2);hi=F.max_pool2d(x,5,1,2)
        mask=(hi+lo)<3.1
        hist=torch.bincount(x[mask].round().long(),minlength=256)
        clip.append(hist.cpu().numpy());meds.append(x.mean((1,2)).cpu().numpy())
    print('normalized spec channels',np.mean(vals,axis=0),'edgeStats',np.median(hrat,axis=0),'mean rgb',np.mean(meds,axis=0))
    print('flat ends',np.sum(clip,axis=0)[:20],np.sum(clip,axis=0)[-20:]);print('top flat',[(np.argsort(-v)[:4]).tolist() for v in clip])
def model(h,s):
    import cv2
    x=R.bicubic(h)
    return cv2.GaussianBlur(x,(0,0),s) if s else x
inspect(R.targets())
for s in [0,.5,.75]:
    print('bic+sigma',s);inspect([model(h,s) for h in R.fit_hr(30)])

