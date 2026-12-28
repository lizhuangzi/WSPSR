import numpy as np,torch,torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=4,suppress=True,linewidth=180)

def fp(img):
    rgb=R.to_t(img)
    y=(rgb*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
    N=96
    x=y.unfold(0,N,N//2).unfold(1,N,N//2).flatten(0,1)
    w=torch.hann_window(N,device='cuda')
    p=torch.fft.fft2((x-x.mean((1,2),keepdim=True))*w[:,None]*w[None,:]).abs().square()
    l=(p+1e-9).log()
    ceps=torch.fft.ifft2(l.mean(0)).real
    # Relative to adjacent parallel lines, how much high-frequency structure
    # survives on the edge? A strong directional imbalance can reveal padding.
    border=[]
    for z in (y,y.T):
        for v in (z,z.flip([0])):
            dx=(v[:,2:]+v[:,:-2]-2*v[:,1:-1]).abs().mean(1)
            dy=(v[1:]-v[:-1]).abs().mean(1)
            border.extend([float((d[:3]/(d[3:10].mean()+1e-8)).mean()) for d in (dx,dy)])
    return ceps.cpu().numpy(),border
def many(ims):
    rows=[fp(im) for im in ims]
    return np.array([a for a,_ in rows]),np.array([a for _,a in rows])
def study(degrade):
    t,bt=many(R.targets())
    hrs=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr(32)]
    b,bb=many([R.bicubic(h) for h in hrs])
    m,bm=many([degrade(h) for h in hrs])
    print('perimeter rel T/B/M',*[np.round(a.mean(0),3) for a in (bt,bb,bm)],flush=True)
    for name,c in [('bicubic',b),('model',m)]:
        d=t.mean(0)-c.mean(0);se=(t.var(0)/len(t)+c.var(0)/len(c)+1e-10)**.5
        z=d/se
        ii=np.arange(-10,11)
        print('cepstrum delta '+name+' center',np.round(d[np.ix_(np.arange(-3,4),np.arange(-3,4))],4))
        coords=[(j,k) for j in range(0,31) for k in range(-30,31) if (j or k>0) and j*j+k*k>=2]
        print('top z (dy,dx,delta,z)',[(j,k,round(float(d[j,k]),4),round(float(z[j,k]),2)) for j,k in sorted(coords,key=lambda pt:-abs(z[pt]))[:18]],flush=True)
        print('top amplitude',[(j,k,round(float(d[j,k]),4),round(float(z[j,k]),2)) for j,k in sorted(coords,key=lambda pt:-abs(d[pt]))[:16]],flush=True)
if __name__=="__main__":
    from axis_candidate import degrade
    study(degrade)
def asym(im):
    x=R.to_t(im)
    y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
    v=y-F.avg_pool2d(F.pad(y[None,None],(2,2,2,2),mode='reflect'),5,1)[0,0]
    # Stabilize the influence of the strongest edges across regions.
    s=F.avg_pool2d(F.pad(v.square()[None,None],(6,6,6,6),mode='reflect'),13,1)[0,0]
    v=(v/(s+.00005).sqrt())[8:-8,8:-8].contiguous()
    vf=torch.fft.rfft2(v)
    c=torch.fft.irfft2(torch.fft.rfft2(v**3)*vf.conj(),s=v.shape)
    return (c/c[0,0]).roll((9,9),(0,1))[:19,:19].cpu().numpy()
def show_asym():
    t=np.array([asym(x) for x in R.targets()])
    b=np.array([asym(R.bicubic(x)) for x in R.fit_hr(32)])
    t=t-t[:,::-1,::-1]; b=b-b[:,::-1,::-1]
    d=t.mean(0)-b.mean(0); z=d/(t.var(0)/len(t)+b.var(0)/len(b)+1e-10)**.5
    print('asymmetry center',np.round(d[6:13,6:13],4))
    coords=[(i,j) for i in range(9,19) for j in range(19) if i!=9 or j>9]
    print('asymmetric lags (dy,dx,delta,z)',[(i-9,j-9,round(float(d[i,j]),4),round(float(z[i,j]),2)) for i,j in sorted(coords,key=lambda pt:-abs(z[pt]))[:14]])
show_asym()
