import numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=180)
x=(R.to_t(R.targets()[0])*255).round()
c=x[0:1,None]
m=F.max_pool2d(c,17,1,padding=8)[0,0]<4
m[:9]=False;m[-9:]=False;m[:,:9]=False;m[:,-9:]=False
for name,s,mask in [('floor',x[0],m),('floorTop',x[0],m & (torch.arange(len(m),device='cuda')[:,None]<60)),('green',x[1],m),('blue',x[2],m)]:
    h=s-F.avg_pool2d(F.pad(s[None,None],(5,5,5,5),mode='reflect'),11,1)[0,0]
    vv=h[mask].var()
    print(name,'mean var',float(s[mask].mean()),float(vv),'cov')
    print(np.array([[float((h*torch.roll(h,(dy,dx),(0,1)))[mask].mean()/vv) for dx in range(-4,5)] for dy in range(-4,5)]))
    print('phase mean/var',[[[round(float(h[dy::4,dx::4][mask[dy::4,dx::4]].mean()),3),round(float(h[dy::4,dx::4][mask[dy::4,dx::4]].var()),3)] for dx in range(4)] for dy in range(4)])
# Normalized patch power in 2D, removing overall contrast. Distinguish directional or radial drop.
def spec(lr):
    v=R.to_t(lr)
    a=(v[0]*.299+v[1]*.587+v[2]*.114).unfold(0,32,16).unfold(1,32,16).flatten(0,1)
    win=torch.hann_window(32,device='cuda')
    p=torch.fft.fftshift(torch.fft.fft2((a-a.mean((-1,-2),keepdim=True))*win[:,None]*win[None,:]),dim=(-1,-2)).abs().square()
    p=p[a.std((-1,-2))>.05]
    p=p/p.sum((-1,-2),keepdim=True)
    p=F.avg_pool2d(p[:,None],2,2).mean(0)[0]
    return (p/p[7:9,7:9].mean()).log10().cpu().numpy()
print('spec target',np.round(spec(R.targets()[0]),1))
print('spec bicubic',np.round(np.mean([spec(R.bicubic(h)) for h in R.fit_hr(10)],0),1))

