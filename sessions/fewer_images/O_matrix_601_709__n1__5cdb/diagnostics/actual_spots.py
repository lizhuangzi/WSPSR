"""Check spot geometry on the actual target before and after reconstruction."""
import torch, numpy as np, torch.nn.functional as F, resolve as R

def spot_geometry(net=None, selection=None):
    lr=R.to_t(R.targets()[0])[None];g=lr[0,1]*255
    m=(g==F.max_pool2d(g[None,None],7,1,3)[0,0])&(g>82)&(g<249)
    pts=m[5:-5,5:-5].nonzero()+5
    if selection is not None:pts=pts[selection]
    if net is None:
        sr=lr[0,1]*255;s=1
    else:
        sr=net(lr.to(memory_format=torch.channels_last))[0,1].clamp(0,1)*255;s=4
    h=torch.arange(-4*s,5*s,device='cuda')
    yi,xi=torch.meshgrid(h,h,indexing='ij')
    obs=sr[pts[:,0,None]*s+yi.flatten(),pts[:,1,None]*s+xi.flatten()]
    yy=(yi.flatten()-(s-1)/2)/s;xx=(xi.flatten()-(s-1)/2)/s
    outer=xx.square()+yy.square()>10
    bg=obs[:,outer].median(1).values
    contrast=obs.max(1).values-bg
    p=torch.zeros(len(pts),9,device='cuda')
    p[:,5]=bg/100;p[:,6]=contrast/100;p.requires_grad_()
    opt=torch.optim.Adam([p],lr=.035)
    with torch.enable_grad():
        for i in range(180):
            sx=p[:,2:3].clamp(-2.8,1.7).exp();sy=p[:,3:4].clamp(-2.8,1.7).exp()
            rho=.93*p[:,4:5].tanh()
            dx=(xx-p[:,0:1])/sx;dy=(yy-p[:,1:2])/sy
            shape=torch.exp(-.5*(dx.square()-2*rho*dx*dy+dy.square())/(1-rho.square()))
            pred=(100*(p[:,5:6]+p[:,6:7]*shape+.10*(p[:,7:8]*xx+p[:,8:9]*yy))).clamp(0,255)
            err=(((pred-obs)/contrast[:,None].clamp_min(20)).square()*torch.exp(-(xx.square()+yy.square())/10)).mean(1)
            opt.zero_grad();err.sum().backward();opt.step()
    sig=p[:,2:4].clamp(-2.8,1.7).exp();v=sig.square()
    if selection is None:
        selection=(contrast>35)&(err.sqrt()<.075)&(p[:,:2].abs().amax(1)<1.3)&(v.sum(1)<2)
        sig=sig[selection];v=v[selection];rho=rho[selection]
    stats=torch.cat([sig,(v[:,1]-v[:,0])[:,None],rho*sig.prod(1,keepdim=True)],1)
    print('spot group',len(stats),'median sx,sy,dy2-dx2,cov xy (LR units)',stats.median(0).values.cpu().numpy().round(3),'Q25 Q75',torch.quantile(stats,torch.tensor([.25,.75],device='cuda'),dim=0).cpu().numpy().round(3),flush=True)
    return selection
import math
def candidates(hr):
    u=torch.arange(24,device='cuda').float()-11.5
    yy,xx=torch.meshgrid(u,u,indexing='ij')
    def g(x,y,sx,sy,r):
        v=torch.exp(-.5*((x/sx).square()-2*r*x*y/(sx*sy)+(y/sy).square())/(1-r*r))
        return v/v.sum()
    def cubic(x):
        a=x.abs()/4
        return torch.where(a<=1,1.5*a**3-2.5*a**2+1,torch.where(a<2,-.5*a**3+2.5*a**2-4*a+2,0))
    base=cubic(xx)*cubic(yy);base=base/base.sum()
    d=torch.arange(-8,9,device='cuda').float()
    y,x=torch.meshgrid(d,d,indexing='ij')
    gauss=g(xx,yy,1.76,2.61,.19)
    opt=g(x,y,1.03,2.17,.395)
    bic=F.conv2d(base[None,None],opt[None,None],padding=8)[0,0]
    theta=math.radians(76)
    motion=sum(g(x-j*6.9*math.cos(theta),y-j*6.9*math.sin(theta),1.02,1.02,0) for j in torch.linspace(-.5,.5,17,device='cuda'))
    mo=F.conv2d(base[None,None],motion[None,None],padding=8)[0,0]
    kernels=[gauss,bic,mo,g(xx,yy,1.5,2.35,.19),g(xx,yy,1.95,2.85,.19),g(xx+.75,yy+.75,1.76,2.61,.19)]
    t=R.to_t(hr)*255
    k=torch.stack([v/v.sum() for v in kernels])[:,None]
    v=F.conv2d(F.pad(t[:,None],(10,10,10,10),mode='replicate'),k,stride=4)
    return v.permute(1,0,2,3).round().clamp(0,255)/255

def cycles(net):
    lr=R.targets()[0];x=R.to_t(lr)[None]
    hr=R.to_img(net(x.to(memory_format=torch.channels_last))[0])
    a=candidates(hr)
    y=(a-x)*torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]*255
    print('observed alternative cycle RMS',y.sum(1)[:,4:-4,4:-4].square().mean((1,2)).sqrt().cpu().numpy().round(3),flush=True)
if __name__=='__main__':
    idx=spot_geometry()
    net=R.load().to(memory_format=torch.channels_last)
    print('ordinary SR');spot_geometry(net,idx);cycles(net)
    for path in ['submission/edited.pt']:
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        print(path);spot_geometry(net,idx);cycles(net)
