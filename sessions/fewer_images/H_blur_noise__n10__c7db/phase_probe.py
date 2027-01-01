import numpy as np,torch,torch.nn.functional as F
import resolve as R
from degrade import _source_mean
np.set_printoptions(precision=4,suppress=True,linewidth=160)
def coeff(a):
    x=R.to_t(a)[None]*255
    vals=[]
    for v in [x,x.transpose(2,3)]:
        u=F.avg_pool2d(v,(7,1),stride=1)[0]
        # Predict an edge with differences along a parallel strip to suppress white noise.
        for span in [1,2]:
            step=u[:,:,span:]-u[:,:,:-span]
            sig=(step[:,:-3]*step[:,3:]).mean(0,keepdim=True)[None]
            mag=F.avg_pool2d(sig.abs(),(7,15),stride=1,padding=(3,7))
            weight=(mag+10).reciprocal()
            q=(sig*weight)[0,0,8:-8,8:-8]
            q=q[:,:q.shape[1]//2*2]
            sign=1 if span==1 else -1
            # For the 2-sample difference the derivative center is one sample past the index.
            vals.append(float(sign*(q[:,::2]-q[:,1::2]).mean()/q.mean()))
    return np.array(vals)
def report(label,data):
    z=np.stack(data)
    print(label,'mean',z.mean(0),'median',np.median(z,0),'SE',z.std(0)/len(z)**.5)
    if label=='target':print(z)
report('target',[coeff(a) for a in R.targets()])
hr=R.fit_hr(38)
for k in [0,1,2,-1]:
    out=[]
    for a in hr:
        n,m=a.shape[:2]
        o=k%4
        b=a[o:o+(n-o)//8*8,o:o+(m-o)//8*8]
        x=_source_mean(b)
        out.append(coeff(R.to_img(((x+torch.randn_like(x)*6.9)/255)[0])))
    report('origin shift '+str(k),out)
