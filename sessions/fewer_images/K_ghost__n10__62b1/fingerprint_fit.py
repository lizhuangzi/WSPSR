import torch, math, numpy as np, resolve as R
import torch.nn.functional as F
torch.manual_seed(39)
rng=np.random.RandomState(87)
dev='cuda'
N=32
def luma(im):
    a=R.to_t(im);return a[0]*.299+a[1]*.587+a[2]*.114
def crop(im,n,size):
    a=luma(im);h,w=a.shape
    return torch.stack([a[j:j+size,i:i+size] for j,i in zip(rng.randint(h-size+1,size=n),rng.randint(w-size+1,size=n))])
ht=torch.cat([crop(im,60,N*4+16) for im in R.fit_hr(38)])[:,None]
T=[crop(im,240,N)[:,None] for im in R.targets()]
filters=torch.tensor([[[0,0,0],[-1,0,1],[0,0,0]],[[0,-1,0],[0,0,0],[0,1,0]],[[0,0,0],[0,-1,0],[0,0,1]],[[0,0,0],[0,-1,0],[1,0,0]],[[0,-1,0],[-1,4,-1],[0,-1,0]],[[1,0,-1],[0,0,0],[-1,0,1]],[[1,-2,1],[-2,4,-2],[1,-2,1]]],device=dev,dtype=torch.float)[:,None]
# odd symmetric filters have to be centered, including the 2 diagonal differences.
filters[2,0]=torch.tensor([[-1,0,0],[0,0,0],[0,0,1]])
filters[3,0]=filters[2,0].flip([-1])
iy,ix=torch.meshgrid(torch.arange(-3,4,device=dev),torch.arange(-3,4,device=dev),indexing='ij')
window=torch.hann_window(N,device=dev)
def features(a):
    f=F.conv2d(a,filters); f=f-f.mean((2,3),keepdim=True)
    f=f/(.00001+f.square().mean((2,3),keepdim=True)).sqrt()
    s=f*f.abs().clamp(max=5)
    ft=torch.fft.rfft2(f)
    st=torch.fft.rfft2(s)
    corr=torch.fft.irfft2((ft*st.conj()).mean(0))
    corr=corr/corr[:,0:1,0:1].clamp_min(1)
    odd=(corr[:,iy,ix]-corr[:,-iy,-ix])
    ap=(a-a.mean((2,3),keepdim=True))*window*window[:,None]
    sp=torch.fft.fft2(ap[:,0]).abs().square()
    sp=sp/(sp.mean((1,2),keepdim=True)+1e-7)
    spec=F.avg_pool2d(torch.fft.fftshift(sp.mean(0))[None,None],3,2,1)[0,0].clamp_min(1e-8).log()
    return odd,spec
Ts=[features(x) for x in T]
to,ts=[torch.stack(g).mean(0) for g in zip(*Ts)]
so,ss=[torch.stack(g).std(0)/math.sqrt(10) for g in zip(*Ts)]
print('odd SNR',((to.abs()/(so+.001)).amax((1,2))).cpu().numpy(),flush=True)
for i in [0,1,4,6]:
    print(i,to[i].cpu().numpy().round(3))
# spectra compare along opposite diagonals and curvature after fitting a smooth scene slope and angle.
fy,fx=torch.meshgrid((torch.arange(16,device=dev)-8)/16,(torch.arange(16,device=dev)-8)/16,indexing='ij')
r=(fx**2+fy**2).sqrt(); valid=r>.11
phi=torch.atan2(fy,fx)
basis=torch.stack([torch.ones_like(r),r.clamp_min(.02).log(),(2*phi).cos(),(2*phi).sin(),(4*phi).cos()],-1)[valid]
coord=torch.arange(-7,8,device=dev).float()
Y,X=torch.meshgrid(coord,coord,indexing='ij')
def bell(cx,cy,lx,ly,corr):
    xx=(X-cx)/lx.clamp(.33,4);yy=(Y-cy)/ly.clamp(.33,4)
    t=corr.clamp(-.9,.9)
    w=torch.exp(-.5*(xx.square()+yy.square()-2*t*xx*yy)/(1-t*t))
    return w/w.sum()
def kernel(p):
    dx,dy,wt,sx,sy,sx2,sy2,c1,c2=p
    a=bell(0,0,sx,sy,c1); b=bell(dx,dy,sx2,sy2,c2)
    return a*(1-wt.clamp(.07,.65))+b*wt.clamp(.07,.65)
with torch.enable_grad():
    for start in [[4.,4.,.28,1.,1.,.7,.7,0.,0.],[3.7,3.7,.4,.55,.55,1.2,1.2,0.,0.]]:
        p=torch.tensor(start,device=dev,requires_grad=True)
        opt=torch.optim.Adam([p],lr=.022)
        ema=p.detach().clone()
        for i in range(310):
            idx=torch.randint(len(ht),(72,),device=dev)
            a=ht[idx]
            if i%2:a=a.transpose(-2,-1)
            a=torch.cat([a,a.flip([-2,-1]),a.flip([-1]),a.flip([-2])])
            k=kernel(p)
            out=F.conv2d(a,k[None,None],stride=4)[:,:,:N,:N]
            odd,spec=features(out)
            d=(spec-ts)[valid]
            coef=torch.linalg.solve(basis.T@basis+torch.diag(torch.tensor([0.,8.,2.,3.,2.],device=dev)),basis.T@d)
            sp_loss=(d-basis@coef).square().mean()+.014*coef[1:].square().mean()
            odd_loss=((odd-to).square()/((so+.004)**2)).mean()
            loss=odd_loss+10*sp_loss
            opt.zero_grad();loss.backward();opt.step()
            ema.lerp_(p.detach(),.035)
            if i in [49,149,309]:print(i,np.round(ema.cpu().numpy(),3),float(odd_loss),float(sp_loss),flush=True)

