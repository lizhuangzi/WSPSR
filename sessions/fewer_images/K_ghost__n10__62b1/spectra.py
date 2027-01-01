import numpy as np, torch
import resolve as R
import torch.nn.functional as F
np.set_printoptions(linewidth=220,precision=2,suppress=True)
def features(img):
    x=R.to_t(img)
    y=x[0]*.299+x[1]*.587+x[2]*.114
    N=64
    a=y.unfold(0,N,32).unfold(1,N,32).reshape(-1,N,N)
    w=torch.hann_window(N,device='cuda')
    z=torch.fft.fftshift(torch.fft.fft2((a-a.mean((1,2),keepdim=True))*w[None,:]*w[:,None]),(-1,-2)).abs().square()
    z=z/(z.flatten(1).mean(1)[:,None,None]+.00001)
    return z.mean(0).cpu().numpy()
t=R.targets(); hrs=R.fit_hr()[:22]; b=[R.bicubic(h) for h in hrs]
ts=np.stack([features(a) for a in t]); bs=np.stack([features(a) for a in b])
def sm(z):
    ix=np.arange(0,64,4)
    return np.array([[np.mean(np.take(np.take(z, np.arange(i-1,i+2),0,mode='wrap'),np.arange(j-1,j+2),1,mode='wrap')) for j in ix] for i in ix])
print('dB contrast target - bicubic, DC centered, step 1/16')
print(np.round(10*np.log10(sm(ts.mean(0))/sm(bs.mean(0))),1))
for v in ts:
    p=sm(v); print('axes +/-diagonal horizontal vertical power normalized to f=1/8',np.round(10*np.log10(np.array([p[range(8,16),range(8,16)],p[range(8,16),range(8,0,-1)],p[8,8:],p[8:,8]])[:,2:]/p[8,10]),1))

