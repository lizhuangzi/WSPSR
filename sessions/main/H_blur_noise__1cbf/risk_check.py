"""Monte Carlo estimate of clean-LR luminance error on actual source observations."""
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import source_signal, degrade, NOISE_SD


def estimate(net, lr, truth=None):
    x = R.to_t(lr)[None]*255
    w = torch.tensor([.299,.587,.114],device="cuda")[:,None,None]
    def projected(obs):
        sr = net(obs/255)[0].clamp(0,1)
        hr = (sr*255).permute(1,2,0).contiguous().cpu().numpy()
        signal = torch.as_tensor(source_signal(hr),device="cuda").permute(2,0,1)
        return (signal*w).sum(0)
    # Estimate the intensity / clipping regime from surrounding pixels only.
    mean = (25*F.avg_pool2d(x,5,stride=1,padding=2)-x)/24
    ok = ((mean[0]>25)&(mean[0]<230)).all(0)
    ok[:8]=False; ok[-8:]=False; ok[:,:8]=False; ok[:,-8:]=False
    if ok.sum()<100:
        return None
    obs=(x[0]*w).sum(0)
    pred=projected(x)
    res=(pred-obs)[ok].square().mean()
    # Central finite difference in 8-bit units, four shared Rademacher probes.
    gen=torch.Generator(device="cuda").manual_seed(4118)
    divergence=0.0
    for _ in range(4):
        z=torch.randint(0,2,x.shape,device="cuda",generator=gen).float()*2-1
        dy=(projected(x+z)-projected(x-z))/2
        divergence += (dy*(w*z[0]).sum(0))[ok].mean()/4
    risk=res-NOISE_SD**2*w.square().sum()+2*NOISE_SD**2*divergence
    result=[float(risk)]
    if truth is not None:
        target=(torch.as_tensor(truth,device="cuda").permute(2,0,1)*w).sum(0)
        result.append(float((pred-target)[ok].square().mean()))
    return result


def run():
    orig=R.load().to(memory_format=torch.channels_last)
    net=R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load("submission/edited.pt",map_location="cpu",weights_only=True),strict=True)
    generic=[]
    for h in R.fit_hr()[40:]:
        a=(h.shape[0]-512)//2; b=(h.shape[1]-512)//2
        hr=np.ascontiguousarray(h[a:a+512,b:b+512])
        generic.append((degrade(hr),source_signal(hr)))
    real=[]
    for lr in R.targets():
        a=(lr.shape[0]-128)//2; b=(lr.shape[1]-128)//2
        real.append((np.ascontiguousarray(lr[a:a+128,b:b+128]),None))
    for label,samples in [('model',generic),('real',real)]:
        results=[]
        for lr,truth in samples:
            scores=[estimate(m,lr,truth) for m in (orig,net)]
            if scores[0] is not None:
                results.append(scores)
        v=np.array(results)
        print(label,'evaluated fields',len(v),'mean rows original/edited, columns SURE / actual when paired',
              np.round(v.mean(0),3),'lower SURE fields',int((v[:,1,0]<v[:,0,0]).sum()),flush=True)

if __name__=='__main__':
    run()

