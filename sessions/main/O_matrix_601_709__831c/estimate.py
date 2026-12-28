import numpy as np, torch, torch.nn.functional as F, resolve as R
np.set_printoptions(precision=3,suppress=True)
D='cuda'; N=64
def power(im,n):
 x=R.to_t(im); x=.299*x[0]+.587*x[1]+.114*x[2]
 y=x.unfold(0,n,n//2).unfold(1,n,n//2); w=torch.hann_window(n,device=D)
 return torch.fft.fft2((y-y.mean((-1,-2),keepdim=True))*w[:,None]*w[None,:]).abs().square().mean((0,1))
def powers(imgs,n):return torch.stack([power(i,n) for i in imgs])
hrs=R.fit_hr(38); P=powers(hrs,4*N)
t=powers(R.targets(),N); b=powers([R.bicubic(i) for i in hrs],N)
f=torch.fft.fftfreq(4*N,device=D); fy,fx=torch.meshgrid(f,f,indexing='ij')
# Smooth/group the 2D spectrum before logarithms. Distinguish corners and signed orientation.
g=torch.fft.fftfreq(N,device=D); v,u=torch.meshgrid(g,g,indexing='ij');A=torch.atan2(v,u).remainder(np.pi);r=torch.hypot(u,v)
masks=[]
for ang in range(0,180,15):
 mask=((A-ang*np.pi/180+np.pi/2).remainder(np.pi)-np.pi/2).abs()<np.pi/24
 for q in np.arange(.075,.69,.05):
  m=mask & ((r-q).abs()<.025)
  if m.sum()>=4:masks.append(m.flatten().float()/m.sum())
M=torch.stack(masks)
def pool(p):return (p.flatten(1)@M.T).clamp_min(1e-15).log10().mean(0)
T=pool(t); B=pool(b)
q=torch.arange(-7.5,8,device=D);a=q.abs()/4
c=torch.where(a<=1,(1.5*a-2.5)*a*a+1,((-.5*a+2.5)*a-4)*a+2)/4
def ft1(k,q,f):return (torch.cos(2*np.pi*f[...,None]*q)*k).sum(-1)
bc=ft1(c,q,fx)*ft1(c,q,fy)
area=ft1(torch.ones(4,device=D)/4,torch.arange(-1.5,2,device=D),fx)*ft1(torch.ones(4,device=D)/4,torch.arange(-1.5,2,device=D),fy)
def fold(p):return p.reshape(-1,4,N,4,N).sum((1,3))/256
ref=pool(fold(P*bc.square()));torch.set_grad_enabled(True)
for form,k in [('point',1),('bilinear',(torch.cos(np.pi*fx)*torch.cos(np.pi*fy))),('area',area),('cubic',bc),('LRgauss',bc),('general',1)]:
 z=torch.tensor([2.55,1.5,1.32,0.,0.,1.],device=D,requires_grad=True)
 opt=torch.optim.Adam([z],lr=.025)
 for it in range(230):
  xx,yy=fx,fy
  if form=='LRgauss':xx,yy=fx.mul(4).add(.5).remainder(1).sub(.5)/4,fy.mul(4).add(.5).remainder(1).sub(.5)/4
  h=xx*z[2].cos()+yy*z[2].sin();v=-xx*z[2].sin()+yy*z[2].cos()
  expo=(h*z[0]).square()+(v*z[1]).square()
  if form=='general':expo=expo.clamp_min(1e-12).pow(z[5])
  K=k*torch.exp(-2*np.pi**2*expo)
  Fpred=pool(fold(P*K.square())+.04*N*N*.14/255**2)
  # Allow different source-vs-generic average scene contrast and power-law slope.
  radial=(M@r.flatten().clamp_min(.025).log10())
  delta=Fpred-ref+B-T+z[3]+z[4]*radial
  loss=delta.square().mean()+.015*z[4].square()
  opt.zero_grad();loss.backward();opt.step()
 print(form,z.detach().cpu().numpy(),float(delta.square().mean().sqrt()),flush=True)

