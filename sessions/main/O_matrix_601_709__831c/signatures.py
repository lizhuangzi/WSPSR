import numpy as np, torch, resolve as R
np.set_printoptions(linewidth=180,precision=3,suppress=True)
def spectra(i):
 x=R.to_t(i); x=.299*x[0]+.587*x[1]+.114*x[2]
 n=128; y=x.unfold(0,n,64).unfold(1,n,64); w=torch.hann_window(n,device='cuda'); y=(y-y.mean((-2,-1),keepdim=True))*w[:,None]*w[None,:]
 return torch.fft.fft2(y).abs().square().mean((0,1))
def stats(imgs):
 spec=[]
 for i in imgs:
  x=R.to_t(i).permute(1,2,0).mul(255).round().int()
  key=x[...,0]*65536+x[...,1]*256+x[...,2]
  uniq,c=key.flatten().unique(return_counts=True); p=uniq[c.topk(10).indices].cpu().numpy()
  print([tuple((int(k//65536),int(k//256%256),int(k%256))) for k in p[:6]])
  spec.append(spectra(i))
 return torch.stack(spec)
def form(s):
 n=s.shape[-1]; f=torch.fft.fftfreq(n,device='cuda'); v,u=torch.meshgrid(f,f,indexing='ij'); r=torch.hypot(u,v); angle=torch.atan2(v,u).remainder(torch.pi)
 out=[]
 for d in np.arange(0,180,15):
  mask=(angle-d*np.pi/180).add(torch.pi/2).remainder(torch.pi).sub(torch.pi/2).abs()<np.pi/24
  pow=torch.stack([s[:,mask & (r>q-.024)&(r<q+.024)].mean(1).log10() for q in [.075,.15,.20,.25,.30,.35,.40,.45,.49]],1)
  out.append((pow-pow[:,:1]).mean(0).cpu().numpy())
 return np.array(out)
t=stats(R.targets());b=stats([R.bicubic(i) for i in R.fit_hr(28)])
print('delta',form(t)-form(b))
x=torch.cat([R.to_t(i).mul(255).round().permute(1,2,0).reshape(-1,3).int() for i in R.targets()])
for lo in range(0,256,8):
 v=x[(x[:,1]>=lo)&(x[:,1]<lo+8)]
 a=v[:,[0,2]]-v[:,1:2]; keep=a.abs().max(1).values<=30; a=a[keep]+30
 if len(a):
  c=(a[:,0]*61+a[:,1]).bincount(minlength=61**2); vals,ind=c.topk(4); print(lo,list(zip((ind//61-30).tolist(),(ind%61-30).tolist(),vals.tolist())))

