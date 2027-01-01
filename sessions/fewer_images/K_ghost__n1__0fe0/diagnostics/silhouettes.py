import numpy as np, torch, resolve as R
from scipy.optimize import least_squares
from scipy.special import ndtr
np.set_printoptions(precision=2,suppress=True,linewidth=170)
im=(R.to_t(R.targets()[0])*255).permute(1,2,0).cpu().numpy()
for tr,lo,hi,s,b in [(0,185,285,.078,74.43),(0,185,285,-.046,425.23),(1,115,185,.684,185.5),(1,325,390,-.694,185.35)]:
 a=im.transpose(1,0,2) if tr else im
 r=np.arange(lo,hi);rc=r-({(0,185):235,(1,115):149.5,(1,325):359.5}[tr,lo])
 center=s*rc+b
 xx=center.astype(int)[:,None]+np.arange(-5,7)
 # normalized linear edge in RGB, with variable slopes
 yy=a[r[:,None],xx]
 def calc(p):
    m,k,sg=p
    v=xx-center[:,None]-m*rc[:,None]-k
    h=ndtr(v/sg)
    X=np.stack([np.ones_like(v),h,v*(1-h),v*h],2)
    coef=np.linalg.pinv(X)@yy
    return v,X@coef-yy,coef,h
 p=least_squares(lambda p:calc(p)[1].flatten(),[0,0,.65],bounds=([-.08,-3,.06],[.08,3,3]),loss='soft_l1',f_scale=2).x
 v,e,c,h=calc(p)
 contrast=np.linalg.norm(c[:,1],axis=-1)
 residual=(e*c[:,None,1,:]).sum(-1)/(contrast[:,None]**2+1e-8)
 print('edge',tr,lo,hi,'fit',p,'contrast med',np.median(contrast),'PSF')
 print('dist, profile, scatter around fit, sample size')
 for i in np.arange(-2.5,2.5,.25):
    m=(v>=i)&(v<i+.25)
    if m.sum():print(round(i+.125,2),np.round(np.percentile((h-residual)[m],[25,50,75]),2),round(np.median(abs(residual[m])),2),int(m.sum()))
 print('paired displacement')
 deriv=np.exp(-.5*(v/p[2])**2)/(p[2]*np.sqrt(2*np.pi))
 d=(deriv*residual).sum(1)/(deriv**2).sum(1)
 print(np.quantile(d,[.01,.1,.5,.9,.99]),'autocorr',np.round([np.corrcoef(d[:-k],d[k:])[0,1] for k in range(1,9)],2),'series',np.round(d[20:50],2))

