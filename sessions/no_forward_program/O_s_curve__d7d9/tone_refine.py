import resolve as R, torch, numpy as np
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=140)
dev='cuda'
def points(im):
    # Use local RGB means where chroma is spatially smooth to reduce rounding error.
    c=R.to_t(im)[None]
    y=.299*c[:,0:1]+.587*c[:,1:2]+.114*c[:,2:3]
    chroma=torch.cat([.56433*(c[:,2:3]-y),.71327*(c[:,0:1]-y)],1)
    spread=F.max_pool2d(chroma,5,1,2)+F.max_pool2d(-chroma,5,1,2)
    avg=F.avg_pool2d(c,3,1,1)[0]
    condition=(spread.amax(1)[0]<2/255)&(chroma[0].abs().amax(0)>4/255)&(avg.amin(0)>.012)&(avg.amax(0)<.99)
    C=avg[:,condition].T
    if len(C)<40:
        ok=(chroma[0].abs().amax(0)>2/255)&(avg.amin(0)>.004)&(avg.amax(0)<.996)
        C=avg[:,ok].T
    keys=(C*127).long()
    ids=keys[:,0]*128**2+keys[:,1]*128+keys[:,2]
    _,rev,cnt=ids.unique(return_inverse=True,return_counts=True)
    ids=torch.multinomial(1/cnt[rev].float(),min(6500,len(C)))
    return C[ids]
def signal(z):
    y=.299*z[...,0]+.587*z[...,1]+.114*z[...,2]
    cb=.564334*(z[...,2]-y)*255
    cr=.713267*(z[...,0]-y)*255
    return .5*((2*torch.pi*cb).cos()+(2*torch.pi*cr).cos())
def score(ims):
    torch.manual_seed(123)
    pts=[points(im) for im in ims]
    n=1536
    stack=torch.stack([p[torch.randint(len(p),(n,),device=dev)] for p in pts])
    train=[0,3,5,8,9,11,12,13,16,18,19]
    test=[i for i in range(20) if i not in train]
    X=stack[train].reshape(-1,3)
    logit=X.logit()
    vals=[]
    for p in np.arange(.54,.711,.005):
        for b in np.arange(-.22,.221,.01):
            w=torch.sigmoid(p*logit+b)
            vals.append([signal(w).mean().item(),p,b])
    vals.sort(reverse=True)
    print('two-param',vals[:4],flush=True)
    for _,p,b in [vals[0],(0,.605,0)]:
        w=torch.sigmoid(p*stack.logit()+b)
        print('per-image logit',p,b,np.round(signal(w).mean(1).cpu().numpy()*100,2))
    full=torch.cat([p[torch.randint(len(p),(6000,),device=dev)] for i,p in enumerate(pts) if i in train])
    init=vals[0]
    grid=torch.linspace(0,1,256,device=dev)
    def curve(grid,p,b):
        return torch.sigmoid(grid.clamp(1.e-7,1-1.e-7).logit()*p+b)
    start=curve(grid,init[1],init[2])
    # Smooth, shared corrections to the inverse lookup table. Endpoint-vanishing
    # splines leave the unobservable additive offset fixed.
    nd=16
    values=torch.zeros(nd-1,device=dev,requires_grad=True)
    n0=(grid*nd).long().clamp(0,nd-1)
    t=grid*nd-n0
    def table():
        d=F.pad(values,(1,1))
        return start+((1-t)*d[n0]+t*d[n0+1])/255
    def lookup(inp,tab):
        left=(inp*255).long().clamp(0,254)
        rem=inp*255-left
        return torch.lerp(tab[left],tab[left+1],rem)
    opt=torch.optim.Adam([values],lr=.08)
    with torch.enable_grad():
        for step in range(420):
            x=full[torch.randint(len(full),(10000,),device=dev)]
            D=F.pad(values,(1,1))
            loss=-signal(lookup(x,table())).mean()+.002*(D[:-2]-2*D[1:-1]+D[2:]).square().mean()+.0003*D.square().mean()
            opt.zero_grad();loss.backward();opt.step()
    tab=table()
    print('spline values',values.detach().cpu().numpy())
    for name,func in [('identity',lambda x:x),('initial',lambda x:curve(x,init[1],init[2])),('spline',lambda x:lookup(x,tab))]:
        q=np.array([signal(func(p)).mean().item()*100 for p in pts])
        print(name,'fit',q[train].mean(),'check',q[test].mean(),'all',np.round(q,2))
    print('inverse table',np.round(tab[::8].detach().cpu().numpy()*255,2))
score(R.targets())


