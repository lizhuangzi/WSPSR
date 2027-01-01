import torch,numpy as np,resolve as R
import torch.nn.functional as F
exec(open('work/edge_fit.py').read().split('torch.manual_seed(1)')[0])
h=R.fit_hr(35)
base=.0
yy,xx=torch.meshgrid(*[torch.arange(-8,9,device='cuda')]*2,indexing='ij')
def make(im,kind):
    x0=-.7;y0=0
    def g(x,y,sx,sy,rho=0):
        u=(xx-x)/sx;v=(yy-y)/sy
        z=(-.5*(u**2+v**2-2*rho*u*v)/(1-rho*rho)).exp();return z/z.sum()
    if kind==0:
        k=.75*g(x0,y0,1.05,1.05)+.25*g(x0+4.5,y0+3.8,.68,.68)
    if kind==1:
        k=.79*g(x0,y0,1.28,1.1,.85)+.21*g(x0+4.6,y0+3.8,.75,.45,.5)
    if kind==2:
        k=.55*g(x0,y0,.5,.5)+.45*g(x0+4.,y0+3.5,1.1,.65,.85)
    if kind==3:
        k=.7*g(x0,y0,1.,1.)+.3*g(x0+4.,y0+4.,1.,1.)
    a=R.to_t(im)[:,None]
    return R.to_img(F.conv2d(F.pad(a,[8]*4,mode='reflect'),k[None,None],stride=4)[:,0])
for kind in range(4):
    torch.manual_seed(3);np.random.seed(3)
    ims=[make(im,kind) for im in h]
    print('candidate',kind); opt_edge(ims)
    exec(open('work/ghost_test.py').read().split('targets=')[0]+open('work/ghost_test.py').read().split('def inverse',1)[1].split('for im in targets:')[0].join(['def inverse','']))
    vals=[]
    for a in ims:
        z=R.to_t(a);rows=[]
        for sign in [-1,1]:
            q=inverse(z,sign,sign,.25)[:,12:-12,12:-12]
            v=q.maximum(1-q)-1
            rows.append([float(v.max()*255),float((v>1/255).float().mean())*100])
        vals.append(rows)
    print('clipping',np.mean(vals,0))

