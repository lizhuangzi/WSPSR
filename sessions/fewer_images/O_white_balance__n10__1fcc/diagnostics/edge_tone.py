import torch,numpy as np,resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=180)
params=[(p,s) for p in [.85,1.,1.15,1.3,1.5,1.7,2.] for s in [-.35,0,.35,.7]]
gain=np.array([233/255,1.,1.1])
def curve(x,p,s):
 v=x**p
 return v+s*v*(1-v)*(2*v-1)
luts=[]
for p,s in params:
 v=np.linspace(0,1,4097)
 luts.append(torch.tensor(np.stack([np.interp(np.arange(256)/255,curve(v,p,s)*g,v) for g in gain]),device='cuda',dtype=torch.float32))
lut=torch.stack(luts)
def scores(a):
 x=torch.as_tensor(a,device='cuda').permute(2,0,1)
 z=x.unfold(1,9,5).unfold(2,9,5).reshape(3,-1,81)
 parts=[]
 for i,j in [(0,1),(2,1),(0,2)]:
    X,Y=z[i].int(),z[j].int()
    xx,yy=X.float()/255,Y.float()/255
    sx,sy=xx.std(1),yy.std(1)
    cor=((xx-xx.mean(1,True))*(yy-yy.mean(1,True))).sum(1)/(sx*sy*80+1e-9)
    ids=(cor.abs()>.93)&(sx>.04)&(sy>.04)&((xx.mean(1)-yy.mean(1)).abs()>.065)&(xx.min(1).values>.008)&(yy.min(1).values>.008)&(xx.max(1).values<gain[i]-.035)&(yy.max(1).values<min(gain[j],1)-.035)
    X,Y=X[ids],Y[ids]
    if not len(X):continue
    if len(X)>3000:
        X=X[::2];Y=Y[::2]
    errs=[]
    for k,(p,s) in enumerate(params):
        u,v=lut[k,i][X],lut[k,j][Y]
        uc,vc=u-u.mean(1,True),v-v.mean(1,True)
        cov=(uc*vc).sum(1,True)
        a1=v.mean(1,True)+cov*uc/uc.square().sum(1,True).clamp_min(1e-10)
        b1=u.mean(1,True)+cov*vc/vc.square().sum(1,True).clamp_min(1e-10)
        yhat=curve(a1.clamp(0,1),p,s)*gain[j]
        xhat=curve(b1.clamp(0,1),p,s)*gain[i]
        errs.append(((xhat*255-X)**2+(yhat*255-Y)**2).mean(1)/2)
    parts.append(torch.stack(errs,1))
 if not parts:return None
 e=torch.cat(parts)
 keep=(e.min(1).values<12)&(e.min(1).values>.02)
 if keep.sum()<15:return None
 e=e[keep].clamp_min(.05).log()
 return (e-e[:,5:6]).mean(0).cpu().numpy()
def report(tag,ims):
 cols=[scores(a) for a in ims]
 cols=np.stack([v for v in cols if v is not None])
 print(tag,'imwise means ranks',np.array([params[z.argmin()] for z in cols]).T,'best means',[(params[k],round(float(cols.mean(0)[k]),4)) for k in cols.mean(0).argsort()[:8]],flush=True)
 print(tag,'per image identity/power1.3/sigmoid',np.round(cols[:,[5,13,7,15,18]],3),flush=True)
report('real',R.targets())
ims=[R.to_t(R.bicubic(a)) for a in R.fit_hr(30)]
for i,p,s in [(0,1.,0),(1,1.35,.16),(2,1.,.7)]:
 report(str((p,s)),[R.to_img(curve(x,p,s)*torch.tensor(gain,device='cuda')[:,None,None]) for x in ims])

