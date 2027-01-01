exec(open('work/fit_kernel.py').read().split("for kind,p0")[0])
from scipy.optimize import least_squares
# FFT of discrete antialias filters and LR ghost with asymmetric/blurred replica
def mtf(v,mode):
    n=np.arange(-10,11)
    if mode=='cubic':
        w=R._cubic((n-.5)/4)
    elif mode=='area':
        w=(abs(n-.5)<2)*1.
    elif mode=='linear':
        w=(abs(n-.5)<1)*1.
    elif mode=='point':
        return 1.
    return np.abs(np.sum(w[:,None,None]*np.exp(-2j*np.pi*(n[:,None,None]-.5)*v),0)/w.sum())
def residual(target,mode,shift,params):
    z=np.log(target+1e-30)
    M=mtf(fx,mode)*mtf(fy,mode)
    D=2*np.pi
    def fun(p):
        dx,dy,g,blur,a,sl,c,s=p
        if shift=='lr':
            base=(ref*(M**2*np.exp(-D**2*blur**2*(fx*fx+fy*fy))).reshape(4,N,4,N)).sum((0,2))
            base*=abs((1-g)+g*np.exp(1j*D*(dx*x+dy*y)/4))**2
        elif shift=='hr':
            A=abs((1-g)+g*np.exp(1j*D*(dx*fx+dy*fy)))**2
            base=(ref*(M**2*A*np.exp(-D**2*blur**2*(fx*fx+fy*fy))).reshape(4,N,4,N)).sum((0,2))
        return (np.log(base+1e-18)-z+a+sl*np.log(r+.01)+c*np.cos(2*ang)+s*np.sin(2*ang))[mask]
    a=least_squares(fun,params,bounds=([0,0,0,0,-40,-2,-1,-1],[12,12,.495,4,40,2,1,1]),max_nfev=60)
    return np.sqrt(np.mean(a.fun**2)),a.x
for shift in ['lr','hr']:
    for mode in ['point','linear','area','cubic']:
        err,p=residual(tar.mean(0),mode,shift,[4,4,.28,.35,0,0,0,0])
        print(shift,mode,round(err,4),np.round(p,3))
# inspect isolated extrema in dark image, normalized 7x7 signed neighborhoods
for im in t[:8]:
    z=R.to_t(im).mean(0,keepdim=True)[None]*255
    l=F.avg_pool2d(F.pad(z,[4]*4,mode='reflect'),9,1); high=z-l
    peak=(high==F.max_pool2d(high,9,1,4))&(high>15)
    tiles=F.unfold(F.pad(z,[3]*4,mode='reflect'),7)[0,:,peak[0,0].flatten()].T.reshape(-1,7,7)
    base=tiles[:,[0,0,6,6],[0,6,0,6]].median(1).values[:,None,None]
    tiles=(tiles-base)/(tiles[:,3:4,3:4]-base).clamp_min(2)
    score=(tiles[:,[0,0,6,6],[0,6,0,6]].abs().mean(1)+tiles[:,:,0].abs().mean(1)+tiles[:,:,6].abs().mean(1))
    print('points',np.round(tiles[score.argsort()[:30]].mean(0).cpu().numpy(),2))

