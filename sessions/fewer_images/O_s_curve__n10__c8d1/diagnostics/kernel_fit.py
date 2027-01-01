import torch,numpy as np,torch.nn.functional as F,resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=190)
hr=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for h in R.fit_hr()[:28]]
def stats(images):
    allstats=[];border=[]
    for im in images:
        x=R.to_t(im)
        y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
        # Windowed local spectra, normalized to remove scene contrast.
        p=y.unfold(0,48,24).unfold(1,48,24).reshape(-1,48,48)
        w=torch.hann_window(48,device='cuda')
        pow=(torch.fft.fft2((p-p.mean((1,2),keepdim=True))*w[None,:,None]*w).abs()**2).clamp_min(1e-12)
        f=torch.fft.fftfreq(48,device='cuda')
        r=(f[:,None]**2+f**2).sqrt()
        pv=torch.stack([pow[:,(r>=a)&(r<a+.05)].mean(1).log10() for a in np.arange(.1,.66,.05)],1)
        s=p.std((1,2))>.025
        allstats.append((pv[s]-pv[s,3,None]).median(0).values)
        b=[]
        for t in (x,x.transpose(1,2)):
            d=t.diff(1,2).abs().mean((0,1))
            b.append(torch.cat([d[:4]/d[4:16].mean(),d[-4:].flip([0])/d[-16:-4].mean()]))
        border.append(torch.stack(b))
    aa=torch.stack(allstats)
    print('spectrum',aa.mean(0).cpu().numpy(), 'se', (aa.std(0)/len(aa)**.5).cpu().numpy())
    print('border',torch.stack(border).median(0).values.cpu().numpy())
def model(h, blur=2.7,g=1.7,shift=-.18,where='after'):
    x=R.to_t(h)[None]
    tone=lambda x:torch.sigmoid(g*torch.logit(x.clamp(1e-7,1-1e-7))+shift)
    if where=='before': x=tone(x)
    t=torch.arange(-9,11,device='cuda')-.5
    k=torch.exp(-.5*(t/blur)**2);k=k/k.sum()
    x=F.pad(x,(8,8,8,8),'replicate')
    x=F.conv2d(x,k.view(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3)
    x=F.conv2d(x,k.view(1,1,-1,1).expand(3,1,-1,1),stride=(4,1),groups=3)
    return R.to_img((tone(x) if where=='after' else x)[0])
def other(h,pre,post):
    x=R.to_t(h)[None]
    if pre:
        k=torch.arange(-8,9,device='cuda');k=torch.exp(-.5*(k/pre)**2);k=k/k.sum()
        x=F.conv2d(F.pad(x,(8,8,8,8),'reflect'),(k[:,None]*k)[None,None].repeat(3,1,1,1),groups=3)
    x=F.interpolate(x,scale_factor=.25,mode='bicubic',antialias=True,align_corners=False)
    if post:
        k=torch.arange(-3,4,device='cuda');k=torch.exp(-.5*(k/post)**2);k=k/k.sum()
        x=F.conv2d(F.pad(x,(3,3,3,3),'reflect'),(k[:,None]*k)[None,None].repeat(3,1,1,1),groups=3)
    return R.to_img(torch.sigmoid(1.8*torch.logit(x.clamp(1e-7,1-1e-7))-.05)[0])
for s in [2.15,2.3,2.45,2.6]:
    print('Gaussian',s);stats([model(h,s,1.8,-.05) for h in hr])
for pre,post in [(1.6,0),(1.95,0),(2.2,0),(0,.5),(0,.56),(0,.61)]:
    print('bicubic',pre,post);stats([other(h,pre,post) for h in hr])
