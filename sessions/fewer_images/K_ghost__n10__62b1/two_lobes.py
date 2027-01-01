exec(open('work/fit_kernel.py').read().split("for kind,p0")[0])
import scipy.ndimage as ndi
# fit two Gaussian spots, permitting different optical bandwidths
def fit2(z,reg=.4,p0=None):
    target=np.log(z+1e-18)
    U=2*np.pi*fx;V=2*np.pi*fy
    rsq=U**2+V**2
    def fun(p):
        dx,dy,w,s1,s2,a,sl,c,s=p
        k=(1-w)*np.exp(-.5*s1**2*rsq)+w*np.exp(-.5*s2**2*rsq+1j*(dx*U+dy*V))
        base=(ref*(np.abs(k)**2).reshape(4,N,4,N)).sum((0,2))
        base=ndi.gaussian_filter(base,.67,mode='wrap')
        res=(np.log(base+1e-18)-target+a+sl*np.log(r+.01)+c*np.cos(2*ang)+s*np.sin(2*ang))[mask]
        return np.r_[res, np.sqrt(len(res))*reg*np.array([sl,.2*c,.25*s])]
    p0=p0 or [4.,3.,.32,.8,1.6,0,0,0,0]
    a=least_squares(fun,p0,bounds=([1,1,.04,.03,.03,-40,-2,-1,-1],[10,10,.65,4,4,40,2,1,1]),max_nfev=65)
    return np.sqrt(np.mean(a.fun**2)),a.x
for reg in [.01,.3,1.]:
    for i,z in enumerate([tar.mean(0)]+(list(tar) if reg==.3 else [])):
        for ss in ([.5,1.5] if i==0 else [.5]):
            err,p=fit2(z,reg,[4.,3.,.32,ss,2.-ss,0,0,0,0]);print(reg,i-1,round(err,4),np.round(p,2))

