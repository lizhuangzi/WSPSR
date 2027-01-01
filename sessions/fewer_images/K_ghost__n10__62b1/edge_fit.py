import torch, resolve as R, numpy as np, math
import torch.nn.functional as F
np.set_printoptions(precision=3,linewidth=200,suppress=True)
def edges(ims):
    patches=[]
    for im in ims:
        a=R.to_t(im)
        z=(a[0]*.299+a[1]*.587+a[2]*.114)[None,None]
        grad=F.pad((z[:,:,1:,1:]-z[:,:,:-1,:-1]).square()+(z[:,:,1:,:-1]-z[:,:,:-1,1:]).square(),(0,1,0,1))
        valid=grad==F.max_pool2d(grad,5,1,2)
        tiles=F.unfold(z,9)[0,:,valid[0,0,4:-4,4:-4].flatten()&(grad[0,0,4:-4,4:-4].flatten()>.0016)].T
        m=tiles.amin(1);s=tiles.amax(1)-m
        tiles=(tiles-m[:,None])/s[:,None].clamp_min(.01)
        patches.append(tiles)
    a=torch.cat(patches)
    yy,xx=torch.meshgrid(*(2*[torch.arange(-4,5,device='cuda')]),indexing='ij')
    xx=xx.flatten();yy=yy.flatten()
    dx=(a@(xx.float()));dy=(a@(yy.float()))
    ang=torch.atan2(dy,dx)
    s=(xx*ang[:,None].cos()+yy*ang[:,None].sin())
    err=((s>0)*1.-a).square().mean(1)
    take=err<.072
    return a[take], ang[take], xx,yy
def opt_edge(ims):
    a,theta,x,y=edges(ims)
    if len(a)>8000:
        ix=torch.randperm(len(a),device='cuda')[:8000];a=a[ix];theta=theta[ix]
    print('patches',len(a),flush=True)
    def run(a,th,model):
        with torch.enable_grad():
            th=th.clone().requires_grad_()
            disp=torch.zeros_like(th).requires_grad_(); blur=torch.full_like(th,-.6).requires_grad_()
            lo=torch.zeros_like(th).requires_grad_(); hi=torch.ones_like(th).requires_grad_()
            if model=='asym':
                prm=torch.tensor([.9,1.,.3],device='cuda',requires_grad=True)
            else: prm=torch.tensor([1.,1.,.35],device='cuda',requires_grad=True)
            opt=torch.optim.Adam([{'params':[th,disp,blur,lo,hi],'lr':.019},{'params':[prm],'lr':.007}])
            for i in range(220):
                dx=th.cos()[:,None];dy=th.sin()[:,None]
                s=x*dx+y*dy-disp[:,None]
                sig=blur.exp()[:,None]
                def step(v):return .5+.5*torch.erf(v/(1.4142*sig))
                if model=='gauss': resp=step(s)
                else:
                    d=prm[0]*dx+prm[1]*dy
                    mix=prm[2].clamp(.05,.95)
                    resp=(1-mix)*step(s+mix*d)+mix*step(s-(1-mix)*d)
                pred=lo[:,None]+(hi-lo)[:,None]*resp
                e=(pred-a).square().mean(1)
                loss=(e+.0001).log().mean()
                opt.zero_grad();loss.backward();opt.step()
            return [v.detach() for v in (e,th,disp,blur.exp(),prm)]
    e,th,di,bl,pr=run(a,theta,'gauss')
    for deg in range(0,180,15):
        mask=torch.remainder(th*180/math.pi-deg+7.5,180)<15
        ok=mask&(e<.004)
        if ok.sum():print('ang',deg,'n',int(ok.sum()),'effective sigma',torch.quantile(bl[ok],torch.tensor([.05,.15,.5,.8],device='cuda')).cpu().numpy())
    good=e<.008
    e2,t,d,b,p=run(a[good],theta[good],'asym')
    print('double fit',p.cpu().numpy(),'residual single -> double',torch.quantile(e[good],torch.tensor([.1,.5,.9],device='cuda')).cpu().numpy(),torch.quantile(e2,torch.tensor([.1,.5,.9],device='cuda')).cpu().numpy())
torch.manual_seed(1)
opt_edge(R.targets())

