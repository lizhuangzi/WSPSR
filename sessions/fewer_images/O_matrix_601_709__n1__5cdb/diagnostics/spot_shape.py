import math,torch,numpy as np,resolve as R,torch.nn.functional as F
torch.manual_seed(4)
x=R.to_t(R.targets()[0])[1:2]*255
peaks=(x==F.max_pool2d(x,9,1,4)) & (x>85)&(x<249)
ids=peaks[0,5:-5,5:-5].nonzero()
z=F.unfold(x[None],11).reshape(121,-1)[:,ids[:,0]*(x.shape[2]-10)+ids[:,1]].T.reshape(-1,11,11)
u=torch.arange(-5,6,device='cuda');yy,xx=torch.meshgrid(u,u,indexing='ij')
outer=xx.square()+yy.square()>16
bg=z[:,outer].median(1).values;ct=z[:,5,5]-bg
obs=(z-bg[:,None,None])/ct[:,None,None]
# Narrow, isolated, high SNR spots. Use the same selection for all kernels.
mask=(ct>45)&(obs[:,outer].square().mean(1).sqrt()<.21)&(obs[:,3:8,3:8].mean((1,2))<.39)
obs=obs[mask];print('n',len(obs))
# Build four plausible kernels on a circular oversampled grid (4 HR samples per LR).
D=44;u=(torch.arange(D,device='cuda')-D//2)/4
yy,xx=torch.meshgrid(u,u,indexing='ij')
def normal(x,y,s1,s2,r):
 return torch.exp(-.5*((x/s1)**2-2*r*x*y/(s1*s2)+(y/s2)**2)/(1-r*r))
def cubic(x):
 a=x.abs();return torch.where(a<1,1.5*a**3-2.5*a**2+1,torch.where(a<2,-.5*a**3+2.5*a**2-4*a+2,0))
def spec(k):
 return torch.fft.rfft2(torch.fft.ifftshift(k/k.sum()))
bic=spec(cubic(xx)*cubic(yy))
g=spec(normal(xx,yy,.43,.65,.20))
b=bic*spec(normal(xx,yy,.235,.535,.45))
ax=math.radians(76);L=1.76
mo=sum(normal(xx-q*L*math.cos(ax),yy-q*L*math.sin(ax),.25,.25,0) for q in torch.linspace(-.5,.5,21,device='cuda'))
mot=bic*spec(mo)
# Fitting the intrinsic light, including core clipping, a broad halo and a tilted background.
def fit(kernel):
 n=len(obs)
 p=torch.zeros(n,10,device='cuda');p[:,3]=.25;p[:,2]=-.6;p[:,5]=-.25;p.requires_grad_()
 opt=torch.optim.Adam([p],lr=.033)
 with torch.enable_grad():
  for i in range(220):
   X=xx[None]-p[:,0,None,None];Y=yy[None]-p[:,1,None,None]
   r2=X.square()+Y.square()
   sig=p[:,2,None,None].clamp(-2,1).exp()
   light=(p[:,3,None,None].exp()*torch.exp(-.5*r2/sig.square())).clamp(max=1)+.12*p[:,4,None,None].exp()*torch.exp(-.5*r2/(sig+1.0).square())
   out=torch.fft.irfft2(torch.fft.rfft2(light)*kernel)[:,2::4,2::4]
   pred=out*p[:,5,None,None].exp()*2+p[:,6,None,None]+.1*(xx[None,2::4,2::4]*p[:,7,None,None]+yy[None,2::4,2::4]*p[:,8,None,None])
   err=((pred-obs).square()/(1+(xx[2::4,2::4].square()+yy[2::4,2::4].square())*.18)).mean((1,2))
   opt.zero_grad();err.sum().backward();opt.step()
 return err.detach()
es=[fit(k) for k in (g,b,mot,(g+b)*.5, g.conj().transpose(0,0))]
v=torch.stack(es);ok=v[:4].min(0).values <.005
print('acceptable',int(ok.sum()),'median and mean RMS',v[:,ok].sqrt().median(1).values.tolist(),v[:,ok].sqrt().mean(1).tolist(),'individual winners',v[:4,ok].argmin(0).bincount(minlength=4).tolist())
print('relative paired RMS vs gaussian',((v[:4,ok]/v[0:1,ok]).sqrt()).median(1).values.tolist())

