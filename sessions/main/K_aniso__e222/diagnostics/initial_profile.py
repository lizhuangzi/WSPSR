import resolve as R, torch, numpy as np
ts=R.targets()
hs=R.fit_hr()
print("shapes", [t.shape[:2] for t in ts],[h.shape[:2] for h in hs])
R.compare(R.bicubic)
for i,t in enumerate(ts):
    x=R.to_t(t)*255
    hist=torch.stack([torch.bincount(a.round().long().flatten(),minlength=256) for a in x])
    if i<3: print("missing",i,[torch.where(h==0)[0].tolist() for h in hist])
    print(i, x.mean((1,2)).tolist(), [torch.quantile(a.flatten()[::3],torch.tensor([.001,.01,.5,.99,.999],device='cuda')).tolist() for a in x])
    if i<4:
        for k in (2,4,8):
            d=(x[:,:,1:]-x[:,:,:-1]).abs().mean((0,1))
            print(k,[round(float(d[a::k].mean()),2) for a in range(k)])
import torch, numpy as np, resolve as R
import torch.nn.functional as F

def props(img):
    x=R.to_t(img)*255
    y=(x*torch.tensor([.299,.587,.114],device=x.device)[:,None,None]).sum(0)
    d={}
    # Directional mean jumps by coordinate modulo 8.
    for name,z in [('H',y),('V',y.T),('CbH',x[2]-y),('CrH',x[0]-y)]:
        v=(z[:,1:]-z[:,:-1]).abs()
        a=torch.stack([v[:,j::8].mean() for j in range(8)])
        d['phase '+name]=a/a.mean()
    # Magnitude of second differences on almost flat patches.
    smooth=F.avg_pool2d(x[None],7,1)
    resid=(x[:,3:-3,3:-3]-smooth[0]).abs()
    sig=F.avg_pool2d(resid.mean(0)[None,None],8,8).flatten()
    d['flat']=torch.quantile(sig,torch.tensor([.005,.02,.1,.25,.5],device=x.device))
    # Relative inter-channel registration from cross-spectrum phase slope.
    h,w=x.shape[1:]
    xw=(x-x.mean((1,2),keepdim=True))*torch.hann_window(h,device=x.device)[:,None]*torch.hann_window(w,device=x.device)[None,:]
    f=torch.fft.fft2(xw)
    for j in [0,2]:
        cross=f[j]*f[1].conj()
        cross=cross/(cross.abs()+1e-6)
        c=torch.fft.ifft2(cross).real.roll((4,4),(0,1))[:9,:9]
        d['lag '+str(j)]=torch.stack([c.argmax()//9-4,c.argmax()%9-4,c[4,4],c[4,3],c[4,5],c[3,4],c[5,4]])
    # Gray-axis displacement and endpoint behavior.
    d['color']=torch.cat([torch.quantile(z.flatten(),torch.tensor([.001,.01,.1,.5,.9,.99,.999],device=x.device)) for z in x])
    d['neutrals']=torch.stack([(x[j]-y)[(x.amax(0)-x.amin(0))<12].mean() for j in (0,1,2)])
    return {k:v.detach().cpu().numpy() for k,v in d.items()}
def describe(ims):
    ds=[props(a) for a in ims]
    for k in ds[0]:
        a=np.stack([d[k] for d in ds])
        print(k,np.round(np.nanmedian(a,axis=0),3),flush=True)
print('target');describe(R.targets())
print('bicubic');describe([R.bicubic(h) for h in R.fit_hr(26)])
