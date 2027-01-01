import numpy as np, torch, resolve as R
import torch.nn.functional as F
x=(R.to_t(R.targets()[0])*255).round()
y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
np.set_printoptions(precision=1,suppress=True,linewidth=180)
# strongest isolated peaks over surroundings
b=F.avg_pool2d(y[None,None],11,1,5)[0,0]
z=y-b
mask=z==F.max_pool2d(z[None,None],13,1,6)[0,0]
inds=(z*mask).flatten().topk(15).indices
for idx in inds[:12]:
 r,c=divmod(int(idx),len(y[0]))
 print(r,c,y[r-3:r+4,c-3:c+4].round().cpu().numpy().astype(int))
# Oriented gradient statistics at scales. Spectral notch localization with varying angular sectors, subset energies by textured/edge patch
n=48
patches=y.unfold(0,n,12).unfold(1,n,12).flatten(0,1)
win=torch.hann_window(n,device='cuda')
p=torch.fft.fft2((patches-patches.mean((-1,-2),keepdim=True))*win[:,None]*win[None,:]).abs().square()
freq=torch.fft.fftfreq(n,device='cuda')
fy,fx=torch.meshgrid(freq,freq,indexing='ij')
radius=(fx**2+fy**2).sqrt()
angle=torch.atan2(fy,fx)
total=p[:,(radius>.08)&(radius<.45)].sum(1)
for threshold in [5,15]:
 sel=patches.std((-1,-2))>threshold
 print('patches',int(sel.sum()))
 for ang in range(0,180,15):
    arn=(angle-ang*np.pi/180).sin().abs()<.15
    print(ang, [round(float((p[:,arn&(radius>=f)&(radius<f+.05)].mean(1)[sel]/total[sel]).clamp_min(1e-12).log10().median()),2) for f in [.125,.175,.225,.275,.325,.375,.425,.475,.525,.575] if ((arn&(radius>=f)&(radius<f+.05)).sum()>0)])
# red floor ranges depending on phase/topography
for r,c in [(10,10),(10,150),(10,300),(10,450),(200,10),(275,120)]:
 print(r,c)
 for ch in x[:,r:r+32,c:c+32]:
    print(float(ch.mean()),float(ch.std()),torch.bincount(ch.flatten().long()).cpu().numpy().nonzero()[0][:15])

