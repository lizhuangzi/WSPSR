import torch, numpy as np, resolve as R
import torch.nn.functional as F
def stats(img):
    x=R.to_t(img)
    y=(x*x.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
    p=y.unfold(0,96,48).unfold(1,96,48).reshape(-1,96,96)
    win=torch.hann_window(96,device='cuda')
    s=torch.fft.fft2((p-p.mean((1,2),keepdim=True))*win[:,None]*win[None,:]).abs().square()
    f=torch.fft.fftfreq(96,device='cuda')
    fy,fx=torch.meshgrid(f,f,indexing='ij')
    r=(fx**2+fy**2).sqrt()
    good=s[:,(r>.1)&(r<.22)].mean(1)
    s=s[good>=good.quantile(.35)]
    ans=[]
    for x0,y0 in [(1,0),(0,1),(.707,.707),(.707,-.707),(.259,.966),(.966,-.259)]:
        # different scene orientations and spectral slopes, normalize per orientation 
        along=fx*x0+fy*y0
        side=fx*y0-fy*x0
        masks=[(side.abs()<.028)&((along-k).abs()<.023) for k in [.08,.14,.2,.26,.32,.38,.44,.48,.53,.59,.65]]
        a=torch.stack([(s[:,m].mean(1)+1e-9).log10() if m.any() else s.new_full((len(s),),float('nan')) for m in masks],1)
        ans.append((a-a[:,1:2]).median(0).values)
    return torch.stack(ans).cpu().numpy()
def sim(hr,sx,sy,deg):
    u=torch.arange(-10,11,device='cuda')
    y,x=torch.meshgrid(u,u,indexing='ij')
    t=np.deg2rad(deg)
    k=torch.exp(-.5*(((x*np.cos(t)+y*np.sin(t))/sy)**2+((-x*np.sin(t)+y*np.cos(t))/sx)**2))
    z=R.to_t(hr)[None]
    filtered=F.conv2d(F.pad(z,(10,)*4,mode='reflect'),(k/k.sum()).expand(3,1,-1,-1),groups=3)
    return R.to_img(F.interpolate(filtered,scale_factor=.25,mode='bicubic',align_corners=False,antialias=True)[0])
ts=R.targets()
hs=R.fit_hr(35)
print('target',(t:=np.stack([stats(x) for x in ts])).mean(0).round(3))
for opt in [None,(.55,2.,78),(.65,2.2,78),(1.,2.1,78)]:
    a=np.stack([stats(R.bicubic(h) if opt is None else sim(h,*opt)) for h in hs])
    diff=t.mean(0)-a.mean(0)
    print(opt,'target minus model',diff.round(2),'stderr',np.sqrt(t.var(0)/10+a.var(0)/len(a))[:,6].round(2))
for i,img in enumerate(ts):
    x=R.to_t(img)*255
    lo=x.amin(0)
    hi=x.amax(0)
    print(i,'bright neutral median',x[:,lo>=lo.quantile(.995)].median(1).values.cpu().numpy(),'deep neutral',x[:,hi<=hi.quantile(.01)].median(1).values.cpu().numpy(),'gray percent',(float((hi-lo<1.5).float().mean())*100))
