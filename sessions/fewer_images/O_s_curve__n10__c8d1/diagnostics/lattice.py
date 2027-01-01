import torch, torch.nn.functional as F, numpy as np, resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=200)
def blur(x,s):
    k=torch.arange(-4,5,device='cuda');k=torch.exp(-.5*(k/s)**2);k=k/k.sum()
    return F.conv2d(F.pad(x[None],(4,4,4,4),'reflect'),(k[:,None]*k)[None,None].repeat(3,1,1,1),groups=3)[0]
def patches(ims):
    pp=[]
    for im in ims:
        x=R.to_t(im)
        pp.append(x.unfold(1,80,80).unfold(2,80,80).reshape(-1,80,80))
    p=torch.cat(pp)[::3]
    p=p[p.std((1,2))>.035]
    return p[:450]
def test(ims):
    p=patches(ims)
    f=torch.fft.fftfreq(80,device='cuda')
    # Approximately smooth monotone tone inverse. Analyze local latent intervals.
    for g in [1.,1.65]:
        x=torch.sigmoid(torch.logit(p.clamp(1e-7,1-1e-7))/g)*255
        fx=torch.fft.fft2(x)
        ok=(p>.17)&(p<.83)&((p-F.avg_pool2d(p[:,None],7,1,3)[:,0]).abs()>.016)
        ok[:,:10]=False;ok[:,-10:]=False;ok[:,:,:10]=False;ok[:,:,-10:]=False
        for s in [.38,.43,.48,.53,.56,.59,.62,.65,.69,.73,.77,.82]:
            u=torch.arange(-4,5,device='cuda')
            k=torch.exp(-.5*(u/s).square());k=k/k.sum()
            H=(k[:,None]*torch.cos(2*torch.pi*u[:,None]*f)).sum(0)
            y=torch.fft.ifft2(fx/(H[:,None]*H).clamp_min(.07)).real[ok]
            # Is there a comb in recovered intensities? Bin by approximate value but
            # avoid biased truncation at bin boundaries using a tapered 8-code window.
            sel=(y>40)&(y<212);y=y[sel]
            ids=((y-40)/8).long(); w=torch.sin(torch.pi*((y-40)/8-ids)).square()
            count=torch.bincount(ids,weights=w,minlength=22).clamp_min(1)
            amps=[]
            for freq in np.linspace(.48,1.6,53):
                ang=y*(2*torch.pi*freq)
                v=torch.bincount(ids,weights=w*ang.cos(),minlength=22).square()+torch.bincount(ids,weights=w*ang.sin(),minlength=22).square()
                amps.append(v.sqrt()/count)
            a=torch.stack(amps); peak=a[:,:21].max(0)
            print('g,s',g,s,'strength',round(float(peak.values.median()),3),'p90',round(float(peak.values.quantile(.9)),3),'freq',np.round(.48+peak.indices[::3].cpu().numpy()*(1.12/52),2),flush=True)
h=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for h in R.fit_hr()[:10]]
b=[R.bicubic(a) for a in h]
tone=lambda x:torch.sigmoid(1.7*torch.logit(x.clamp(1e-7,1-1e-7))-.18)
for name,ims in [('real',R.targets()),('HR gaussian',[degrade(a) for a in h]),('rounded bicubic + LR blur + tone',[R.to_img(tone(blur(R.to_t(a),.59))) for a in b])]:
    print(name);test(ims)

