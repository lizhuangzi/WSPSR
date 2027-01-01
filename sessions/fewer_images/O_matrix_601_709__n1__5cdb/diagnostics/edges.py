import numpy as np, torch, math, resolve as R, torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=180)
def fit(a):
 x=(R.to_t(a)*255)[None]
 lum=(x*torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]).sum(1,keepdim=True)
 dx=(lum[:,:,4:-4,5:-3]-lum[:,:,4:-4,3:-5])/2
 dy=(lum[:,:,5:-3,4:-4]-lum[:,:,3:-5,4:-4])/2
 v=(dx.square()+dy.square()).sqrt()
 good=(v==F.max_pool2d(v,3,1,1)) & (v>9)
 ids=good[0,0].nonzero()
 patches=F.unfold(x,9).reshape(3,81,-1)[:,:,ids[:,0]*v.shape[-1]+ids[:,1]].permute(2,0,1)
 iv=good.nonzero(as_tuple=True)
 theta=torch.atan2(dy[iv],dx[iv]);n=len(theta)
 theta=theta.detach().requires_grad_()
 params=torch.zeros(3,n,device='cuda',requires_grad=True)
 u=torch.arange(-4,5,device='cuda').float()
 yy,xx=torch.meshgrid(u,u,indexing='ij');xx=xx.flatten()[None];yy=yy.flatten()[None]
 tgt=patches-patches.mean(-1,keepdim=True)
 den=tgt.square().sum((1,2)).clamp_min(1)
 opt=torch.optim.Adam([params,theta],lr=.055)
 with torch.enable_grad():
  for i in range(85):
   d=xx*theta.cos()[:,None]+yy*theta.sin()[:,None]+params[0,:,None]
   t=yy*theta.cos()[:,None]-xx*theta.sin()[:,None]
   d=d+params[2,:,None].clamp(-.08,.08)*t.square()
   s=params[1,:,None].clamp(-2,1.5).exp()
   w=torch.erf(d/(s*math.sqrt(2)))
   w=w-w.mean(-1,keepdim=True)
   contrast=(tgt*w[:,None]).sum(-1)/w.square().sum(-1,keepdim=True).clamp_min(1e-6)
   err=(tgt-w[:,None]*contrast[:,:,None]).square().sum((1,2))/den
   opt.zero_grad();err.sum().backward();opt.step()
 return torch.stack((theta.detach().rad2deg()%180,params[1].exp().detach(),err.detach(),params[0].detach(),contrast.detach().norm(dim=1)),1)
def show(out,name):
 print(name)
 for k in range(8):
  org=out[((out[:,0]-22.5*k+90)%180-90).abs()<11.25]
  z=org[(org[:,2]<.035)&(org[:,3].abs()<1.2)]
  fine=org[org[:,2]<.012]
  print(k*22.5,len(z),torch.quantile(z[:,1],torch.tensor([.05,.15,.3,.5,.8],device='cuda')).tolist() if len(z)>0 else '-', 'clean',len(fine),round(float(fine[:,1].median()),3) if len(fine) else '-')
if __name__=='__main__':
 show(fit(R.targets()[0]),'target')
 hrs=R.fit_hr(15)
 show(torch.cat([fit(R.bicubic(a)) for a in hrs]),'bicubic')

