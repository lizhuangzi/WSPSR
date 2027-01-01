import torch, numpy as np, math, resolve as R, torch.nn.functional as F
def shifts(a):
 x=(R.to_t(a)*255)[None]
 H,W=x.shape[-2:]
 lum=x.mean(1,keepdim=True)
 dx=(lum[:,:,4:-4,5:-3]-lum[:,:,4:-4,3:-5])/2
 dy=(lum[:,:,5:-3,4:-4]-lum[:,:,3:-5,4:-4])/2
 mag=(dx.square()+dy.square()).sqrt()
 iv=((mag==F.max_pool2d(mag,3,1,1)) & (mag>9)).nonzero(as_tuple=True)
 y,c=iv[-2:]
 patch=F.unfold(x,9).reshape(3,81,-1)[:,:,y*(W-8)+c].permute(2,0,1)
 theta=torch.atan2(dy[iv],dx[iv]);n=len(theta)
 params=torch.zeros(n,3,2,device='cuda',requires_grad=True)
 curv=torch.zeros(n,device='cuda',requires_grad=True)
 theta.requires_grad_()
 u=torch.arange(-4,5,device='cuda').float()
 yy,xx=torch.meshgrid(u,u,indexing='ij');xx=xx.flatten()[None];yy=yy.flatten()[None]
 tgt=patch-patch.mean(-1,keepdim=True)
 den=tgt.square().sum(2,keepdim=True).clamp_min(4000)
 opt=torch.optim.Adam([params,theta,curv],lr=.04)
 with torch.enable_grad():
  for i in range(125):
   d=xx*theta.cos()[:,None]+yy*theta.sin()[:,None]
   t=yy*theta.cos()[:,None]-xx*theta.sin()[:,None]
   d=d+curv[:,None].clamp(-.075,.075)*t.square()
   w=torch.erf((d[:,None]+params[:,:,0:1])/(params[:,:,1:2].clamp(-1.8,1.5).exp()*math.sqrt(2)))
   w=w-w.mean(-1,keepdim=True)
   scale=(tgt*w).sum(-1,keepdim=True)/w.square().sum(-1,keepdim=True).clamp_min(.005)
   err=(tgt-w*scale).square().sum(-1,keepdim=True)/den
   loss=err.sum()
   opt.zero_grad();loss.backward();opt.step()
 # n dot (delta x,delta y) = change in fitted edge location
 dirs=torch.stack([theta.cos(),theta.sin()],1)
 def regress(z,disp):
  # iteratively reweighted least squares, median residual criterion
  A=dirs[z];v=disp[z];wt=torch.ones_like(v)
  for _ in range(12):
   coef=torch.linalg.lstsq(A*wt[:,None],v[:,None]*wt[:,None]).solution[:,0]
   wt=(A@coef-v).abs().clamp_min(.07).rsqrt()
  return np.round(coef.cpu().numpy(),3),round(float((v-A@coef).abs().median()),3)
 for j in [0,2]:
  ok=(err[:,j,0]<.035)&(err[:,1,0]<.035)&(scale[:,j,0].abs()>12)&(scale[:,1,0].abs()>12)&(params[:,j,0].abs()<1.7)&(params[:,1,0].abs()<1.7)
  disp=params[:,1,0]-params[:,j,0]
  for region in [torch.ones_like(ok), c<W*.35, c>W*.65, (c>=W*.35)&(c<=W*.65), y>H*.55,y<H*.55]:
   z=ok&region
   if z.sum()>5:print(j,'edges',int(z.sum()),regress(z,disp),'median delta sigma',float((params[:,j,1].exp()-params[:,1,1].exp())[z].median()))
shifts(R.targets()[0])


def boundaries(a):
 x=R.to_t(a)*255
 for axis in [0,1]:
  for reverse in [False,True]:
   z=x.transpose(1,2) if axis else x
   if reverse:z=z.flip((1,))
   # Restrict to sky (red zero throughout all 15 lines).
   mask=z[0,:15].amax(0)<.1
   mask=F.avg_pool1d(mask[None,None].float(),9,1)[0,0]>.999
   # Detrend along the boundary to isolate fine-scale noise.
   d=z[:,:15,4:-4]-F.avg_pool1d(z[:,:15],9,1)
   d=d[:,:,mask]
   if d.shape[-1]<8:continue
   for j in [1,2]:
    v=d[j]
    corr=(v[:-1]*v[1:]).mean(1)/(v[:-1].square().mean(1)*v[1:].square().mean(1)).sqrt()
    print('boundary',axis,reverse,'samples',d.shape[-1], 'ch',j,'sd',v.std(1).cpu().numpy().round(2),'lag1',corr.cpu().numpy().round(2),'means',z[j,:13,4:-4][:,mask].mean(1).cpu().numpy().round(3))
boundaries(R.targets()[0])

