import torch, numpy as np, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def measure(a):
 x=R.to_t(a)
 n=48
 p=x.unfold(1,n,24).unfold(2,n,24)
 rows,cols=p.shape[1:3]
 p=p.reshape(3,-1,n,n)
 win=torch.hann_window(n,device='cuda')
 f=torch.fft.fft2((p-p.mean((-1,-2),keepdim=True))*win[:,None]*win[None])
 fx=torch.fft.fftfreq(n,device='cuda')[None,:];fy=fx.T
 out=[]
 for ch in [0,2]:
    cross=f[ch]*f[1].conj()
    def est(s):
        # Fit phase ramp in an intermediate-frequency band, plus channel
        # high/low relative bandwidth and coherence.
        s=s/(s.abs().mean((-1,-2),keepdim=True)+1e-9)
        z=s.mean(0)
        res=[]
        for low,hi in [(.065,.23),(.23,.42)]:
            m=((fx**2+fy**2)>=low**2)&((fx**2+fy**2)<hi**2)
            w=z.real.clamp_min(0)**.6
            X=torch.stack([fx.expand(n,n)[m],fy.expand(n,n)[m]],1)
            v=torch.linalg.lstsq(X*w[m][:,None],z.angle()[m][:,None]*w[m][:,None]).solution.flatten()/(-2*np.pi)
            res+=v.tolist()
        return res
    vals=est(cross)
    yy,xx=torch.meshgrid(torch.linspace(-1,1,rows,device='cuda'),torch.linspace(-1,1,cols,device='cuda'),indexing='ij')
    quadrants=[est(cross[m.flatten()])[:2] for m in [(xx<0)&(yy<0),(xx>0)&(yy<0),(xx<0)&(yy>0),(xx>0)&(yy>0)]]
    deltas=np.array(quadrants)
    rad=(deltas[:,0]@[-1,1,-1,1]+deltas[:,1]@[-1,-1,1,1])/8
    out.append(vals+[rad])
 return np.array(out)
for title,ims in [('target',R.targets()),('bicubic',[R.bicubic(a) for a in R.fit_hr(32)])]:
 v=np.stack([measure(a) for a in ims])
 if title=='target':print('R-G and B-G per image: x,y at two bands and radial differential',v)
 print(title,v.mean(0),v.std(0)/len(v)**.5)


