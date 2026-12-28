import resolve as R
import numpy as np
import torch
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def kernel(sx,sy,angle,base):
    p=torch.arange(-16,17,device='cuda').float()
    y,x=torch.meshgrid(p,p,indexing='ij')
    a=np.deg2rad(angle)
    U=x*np.cos(a)+y*np.sin(a)
    V=-x*np.sin(a)+y*np.cos(a)
    G=torch.exp(-.5*((U/sy)**2+(V/sx)**2))
    G=G/G.sum()
    q=torch.arange(-7.5,8,device='cuda')/4
    z=q.abs()
    b=torch.where(z<1,1.5*z**3-2.5*z**2+1,torch.where(z<2,-.5*z**3+2.5*z**2-4*z+2,0))
    if base=='point':
        b=(z==z.min()).float()
    if base=='area':
        b=(z<.5).float()
    b=b/b.sum()
    K=F.conv2d((b[:,None]*b)[None,None],G[None,None],padding=32)
    return K/K.sum()
def filterim(hr,K):
    c=R.to_t(hr).unsqueeze(1)
    pad=(K.shape[2]-4)//2
    return F.conv2d(F.pad(c,(pad,)*4,mode='reflect'),K,stride=4)[:,0].mul(255).round().clamp(0,255)/255
def signature(img):
    y=(img*img.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
    N=64
    w=torch.hann_window(N,device='cuda')
    t=torch.fft.fftfreq(N,device='cuda')
    fy,fx=torch.meshgrid(t,t,indexing='ij')
    rr=(fx*fx+fy*fy).sqrt()
    angle=torch.atan2(fy,fx).rad2deg()%180
    p=y.unfold(0,N,32).unfold(1,N,32).reshape(-1,N,N)
    P=torch.fft.fft2((p-p.mean((1,2),keepdim=True))*w[:,None]*w).abs().square()
    P=P/(P[:,(rr>.06)&(rr<.12)].mean(1)[:,None,None]+1.e-5)
    P=P.mean(0)
    freq=[]
    for theta in range(0,180,30):
        mask=(((angle-theta+90)%180)-90).abs()<15
        bands=torch.stack([P[mask&(rr>=lo)&(rr<lo+.08)].mean() for lo in [.08,.2,.32,.42]])
        freq.append((bands[1:]/bands[:1]).log10())
    edge=[]
    for u in [y,y.T]:
        # Width of sharp monotonic edges along scanlines, with little transverse gradient.
        d=u[:,1:]-u[:,:-1]
        mid=d[4:-4,4:-4]
        scale=u[4:-4,9:]-u[4:-4,:-9]
        cross=(u[5:-3,5:-4]-u[3:-5,5:-4]).abs()
        peak=(mid.abs()>=d[4:-4,3:-5].abs())&(mid.abs()>=d[4:-4,5:-3].abs())
        mono=d.abs().unfold(1,9,1).sum(-1)[4:-4] < 1.2*scale.abs()+.01
        mask=peak&mono&(cross<.38*mid.abs())&(scale.abs()>.08)
        vals=(mid/(scale+1.e-7))[mask]
        vals=vals[(vals>0)&(vals<1.3)]
        edge.append(torch.quantile(vals,vals.new_tensor([.5,.8,.95,.99])) if len(vals)>10 else u.new_full((4,),float('nan')))
    return torch.stack(freq).cpu().numpy(),torch.stack(edge).cpu().numpy()
def measure(imgs):
    vals=[signature(a) for a in imgs]
    return tuple(np.nanmedian(v,0) for v in zip(*vals))
if __name__=='__main__':
    tar=measure(R.to_t(a) for a in R.targets())
    print('target freq',tar[0],'edge',tar[1],flush=True)
    hrs=R.fit_hr(38)
    crops=[]
    for i,h in enumerate(hrs):
        H,W=h.shape[:2]
        y,x=max(0,(H-896)//2),max(0,(W-896)//2)
        crops.append(np.ascontiguousarray(h[y:y+896,x:x+896]))
    for base,sx,sy in [('cubic',.3,.3),('cubic',.6,1.8),('cubic',.8,2.),('cubic',1.0,2.3),('point',1.5,2.4),('point',1.7,2.6),('area',1.0,2.2)]:
        K=kernel(sx,sy,75,base)
        sig=measure(filterim(h,K) for h in crops)
        print(base,sx,sy,'freq errors',sig[0]-tar[0],'edge',sig[1],flush=True)


