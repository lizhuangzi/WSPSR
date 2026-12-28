import numpy as np, torch,cv2
import resolve as R
from pilot_model import degrade
h=R.fit_hr(36)
t=R.targets()
def jpg(x):
    return cv2.imdecode(cv2.imencode('.jpg',np.ascontiguousarray(x[...,::-1]),[1,61])[1],1)[...,::-1].copy()
def report(ims):
    p=R.profile(ims)
    extra={}
    for a in ims:
        r,g,b=R.to_t(a)*255
        y=.299*r+.587*g+.114*b
        for k,v in [('mean',y.mean()),('white',(y>245).float().mean()),('black',(y<10).float().mean())]:
            extra.setdefault(k,[]).append(float(v))
    p.update({k:np.array(v) for k,v in extra.items()})
    return p
hh=[np.ascontiguousarray(a[:a.shape[0]//8*8,:a.shape[1]//8*8]) for a in h]
b=[R.bicubic(a) for a in hh]
c=[degrade(a) for a in hh]
print('agreement',np.max(np.abs(c[0].astype(float)-jpg(b[0]))))
tar,base,model=map(report,[t,b,c])
for k,v in tar.items():
    w=model[k]
    print(k, 'target bicubic jpeg61 z',*np.round([v.mean(),base[k].mean(),w.mean(),(w.mean()-v.mean())/np.sqrt(w.var(ddof=1)/len(w)+v.var(ddof=1)/len(v)+1e-15)],4))
# Compare per-image quantiles, especially medians and highlight limits.
for label,ims in [('target',t),('jpeg',c)]:
    print(label)
    for a in ims:
        x=R.to_t(a)*255
        y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
        q=torch.quantile(y.flatten(),torch.tensor([.001,.01,.1,.5,.9,.99,.999],device='cuda'))
        print(q.round().int().tolist(),end=' ')
    print()
