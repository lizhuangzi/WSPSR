import numpy as np, torch, resolve as R
from scipy.optimize import least_squares
a=R.targets()[0][...,0].astype(float)
def fit(im,rng,guess,slope,sign):
 rows=np.arange(*rng);g=guess+slope*(rows-rng[0]); ix=g.astype(int)[:,None]+np.arange(-5,7)
 v=im[rows[:,None],ix]; t=(rows-rows.mean())/(len(rows)/2)
 pks=(np.diff(v,axis=1)*sign).argmax(1)
 ok=(abs(g-(ix[np.arange(len(ix)),pks]+.5))<2.5)&(np.diff(v,axis=1)[np.arange(len(ix)),pks]*sign>12)
 if ok.sum()<12:
  print('sparse',rng,guess,ok.sum());return
 # Allow a curved boundary, varying edge amplitude and shading gradient inside metal.
 t=t[ok,None];g=g[ok,None];ix=ix[ok];v=v[ok]; win=(ix-g)*sign
 valid=(win>=-3.6)&(win<=2.8)
 def calc(p):
  c=g+p[0]+p[1]*t+p[2]*(t*t)
  d=(ix-c)*sign/(1+slope**2)**.5
  sd=p[3]
  phi=np.exp(-.5*(d/sd)**2)/np.sqrt(2*np.pi)
  from scipy.special import ndtr
  cdf=ndtr(d/sd)
  f=(p[4]+p[5]*t+p[6]*t*t)*cdf+(p[7]+p[8]*t)*(d*cdf+sd*phi)+p[9]*((sd*sd+d*d)*cdf+d*sd*phi)+p[10]
  return f
 p0=[0,0,0,.45,100,0,0,0,0,0,1]
 res=least_squares(lambda p:(calc(p)-v)[valid],p0,loss='soft_l1',f_scale=1.5,max_nfev=120,bounds=([-3,-3,-3,.10,0,-200,-200,-300,-150,-150,0],[3,3,3,1.4,400,200,200,300,150,150,4]))
 print('edge',rng,guess,slope,sign,'#',ok.sum(),'sigma LR',round(res.x[3],3),'rmse',np.round(np.percentile(abs(calc(res.x)-v)[valid],[50,90]),2),'params',np.round(res.x,2))
for args in [((337,398),200.5,-.697,-1),((337,398),139.55,-.126,-1),((115,168),135.3,.090,-1),((121,163),165.9,.678,-1),((342,392),197.2,-.704,-1),((344,391),173.3,-.689,1),((118,171),142.2,.685,1)]:
 fit(a.T,*args)

