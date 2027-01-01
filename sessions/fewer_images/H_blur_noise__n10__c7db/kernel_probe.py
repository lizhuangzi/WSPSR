import resolve as R
import torch, numpy as np, math
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=200)
torch.manual_seed(11)
device='cuda'
def statistics(a):
    x=R.to_t(a).unsqueeze(0)*255
    # Smooth only parallel to each near-axis-aligned edge. Detect the strongest isolated steps.
    profiles=[]
    for v in [x,x.transpose(-1,-2)]:
        u=F.avg_pool2d(v.mean(1,keepdim=True),(7,1),stride=1)[0,0]
        line=u.unfold(-1,11,1)
        g=line[...,1:]-line[...,:-1]
        sign=(line[...,8:].mean(-1)-line[...,:3].mean(-1)).sign()
        g=g*sign[...,None]
        strength=(line[...,8:].mean(-1)-line[...,:3].mean(-1)).abs()
        mask=(g[...,4]>=g.amax(-1)) & (strength>40) & (g.amin(-1)>-.12*strength)
        if mask.any():
            gz=g[mask]; st=strength[mask]
            # normalized second moment and peak slope, smooth tails discarded
            profiles.append(torch.stack([gz[:,4]/st,(gz[:,3]+gz[:,4]+gz[:,5])/st],1))
    if profiles:
        edge=torch.cat(profiles).quantile(torch.tensor([.5,.9,.98],device=device),dim=0).T.flatten()
    else: edge=torch.full((6,),float('nan'),device=device)
    u=x[0].unfold(1,64,32).unfold(2,64,32).reshape(3,-1,64,64)
    win=torch.hann_window(64,device=device)
    f=torch.fft.fft2((u-u.mean((-2,-1),keepdim=True))*win[:,None]*win)
    z=((f[0]*f[1].conj()+f[1]*f[2].conj())*.5).real.mean(0)
    r=torch.fft.fftfreq(64,device=device)
    r=(r[:,None]**2+r**2)**.5
    bands=[(.06,.12),(.12,.18),(.18,.24),(.24,.30),(.30,.36),(.36,.42),(.42,.48),(.48,.54),(.54,.60),(.60,.67)]
    spec=torch.stack([z[(r>lo)&(r<=hi)].mean() for lo,hi in bands])
    spec=(spec/spec[1]).clamp_min(1e-6).log10()
    return torch.cat([edge,spec]).cpu().numpy()
def base(a,s):
    x=R.to_t(a)[None]
    if s:
        t=torch.arange(-9,10,device=device); k=(-t.square()/(2*s*s)).exp(); k=k/k.sum()
        x=F.conv2d(F.pad(x,(9,9,0,0),mode='reflect'),k.view(1,1,1,-1).expand(3,1,1,-1),groups=3)
        x=F.conv2d(F.pad(x,(0,0,9,9),mode='reflect'),k.view(1,1,-1,1).expand(3,1,-1,1),groups=3)
    return F.interpolate(x,scale_factor=.25,mode='bicubic',align_corners=False,antialias=True)
def compare(a):
    a=np.stack(a)
    return np.round(np.nanmedian(a,0),3),np.round(np.nanstd(a,0)/len(a)**.5,3)
tar=R.targets()
print('target',compare([statistics(a) for a in tar]),flush=True)
hrs=R.fit_hr(38)
for s in [0,1.2,1.6,2,2.4,2.8]:
    res=[]
    for a in hrs:
        lr=base(a,s)
        b=R.to_img((lr+torch.randn_like(lr)*(6.9/255))[0])
        res.append(statistics(b))
    print('sigma',s,compare(res),flush=True)
for name,imgs in [('tar',tar),('generic',[R.bicubic(h) for h in hrs])]:
    print(name,'quantiles of 7x7 averaged Y per image')
    rows=[]
    for a in imgs:
        u=F.avg_pool2d(R.to_t(a)[None],7,7)[0]
        y=(u*torch.tensor([.299,.587,.114],device=device)[:,None,None]).sum(0)*255
        rows.append(torch.quantile(y,torch.tensor([.001,.01,.05,.25,.5,.75,.95,.99,.999],device=device)).cpu().numpy())
    print('median',np.median(rows,0),'mean',np.mean(rows,0),'SE',np.std(rows,0)/len(rows)**.5)
    if name=='tar':print(np.stack(rows))
print(torch.cuda.get_device_name(),torch.cuda.mem_get_info(),flush=True)
