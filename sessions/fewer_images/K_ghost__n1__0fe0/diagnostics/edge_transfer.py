# Estimate projected line spread from long, straight silhouette edges of the structure.
import numpy as np, torch, resolve as R
from scipy.optimize import least_squares
from scipy.special import ndtr
a=R.targets()[0]
# For each scan row, find the strongest color-vector edge in a hand-localized
# strip. Fit the same geometry to all scan rows, allowing each row its own planes.
for transpose, rows,ends,half in [
(False,(180,290),(71,78),6),(False,(180,290),(87,94),6),
(False,(180,290),(432,425),6),(False,(180,290),(447,440),6),
(True,(103,173),(134,142),7),(True,(110,165),(116,114),5),
(True,(107,192),(155,216),5),(True,(110,193),(145,203),5),
(True,(320,399),(212,155),6),(True,(320,398),(199,145),6),
(False,(210,315),(213,175),6),(False,(210,315),(294,329),6)]:
 im=R.to_t(a).permute(1,2,0)*255
 if transpose: im=im.transpose(0,1)
 row=torch.arange(*rows,device='cuda')
 centers=torch.linspace(*ends,len(row),device='cuda')
 sl=torch.arange(-half,half+1,device='cuda')+centers.round().long()[:,None]
 data=im[row[:,None],sl]
 grad=(data[:,2:]-data[:,:-2]).square().sum(2)
 xx=sl.gather(1,grad.argmax(1,keepdim=True)+1)[:,0].cpu().numpy()
 rr=row.cpu().numpy()-np.mean(rows)
 fit=least_squares(lambda p:xx-p[0]*rr-p[1],[0,np.mean(ends)],loss='soft_l1',f_scale=.3)
 ix=abs(fit.fun)<1.4
 if ix.mean()<.45:continue
 s,b=fit.x
 # Measure center of gradient and width accounting for unequal contrast and local slope.
 x=sl.cpu().numpy()-s*rr[:,None]-b
 y=data.cpu().numpy()
 def residual(p):
    slope,bias,sd=p
    v=x-slope*rr[:,None]-bias
    h=ndtr(v/sd)
    X=np.stack([np.ones_like(v),h,v*(1-h),v*h],2)
    yp=X@np.linalg.pinv(X)@y
    return (yp-y)[ix].flatten()
 f=least_squares(residual,[0,0,.75],bounds=([-.03,-2,.1],[.03,2,3]),loss='soft_l1',f_scale=3)
 print(transpose,rows,ends,'line',np.round([s,b],3),'selected',round(ix.mean(),2),'projected sigma LR',round(f.x[2]/np.sqrt(1+s*s),3),'rms',round(np.sqrt((f.fun**2).mean()),2),flush=True)

