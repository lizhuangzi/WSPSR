import numpy as np, torch, resolve as R
import torch.nn.functional as F
def analyze(imgs,tag):
    print(tag)
    bins=[]; flat_stats=[]; powers=[]; channel_hist=[]
    texture=[]; allq=[]
    for i,img in enumerate(imgs):
        x=R.to_t(img)[None]*255
        # disjoint 8x8 patches; independent smoothness estimate from four quadrant means
        p=F.unfold(x,8,stride=8)[0].T.reshape(-1,3,8,8)
        m=p.mean((2,3)); quad=p.reshape(-1,3,2,4,2,4).mean((3,5))
        score=quad.var((2,3)).mean(1)
        # Second-order orthogonal Haar coefficient.
        z=(p[:,:,::2,::2]-p[:,:,1::2,::2]-p[:,:,::2,1::2]+p[:,:,1::2,1::2])/2
        cov=z.flatten(2)@z.flatten(2).transpose(1,2)/16
        idx=(score<torch.quantile(score,.25))&(m.min(1).values>16)&(m.max(1).values<239)
        if idx.any():
            flat_stats.append(cov[idx].mean(0).cpu().numpy())
        for j in range(3):
            for bucket in range(8):
                mask=(m[:,j]>max(16,bucket*32))&(m[:,j]<min(239,bucket*32+32))
                if mask.sum()>10:
                    k=mask & (score<=torch.quantile(score[mask],.25))
                    bins.append((j,bucket,float(cov[k,j,j].mean())))
        allq.append(torch.quantile(m,torch.tensor([.001,.01,.1,.5,.9,.99,.999],device='cuda'),dim=0).cpu().numpy())
        # Means of largest low variance near-flat patches and repeated near-white patches
        smooth=score<torch.quantile(score,.20)
        for j in range(3):
            channel_hist.append((j,torch.bincount(m[smooth,j].round().long(),minlength=256).cpu().numpy()))
        print(i,'q1,50,99,999',np.round(allq[-1][[1,3,5,6]],1).tolist(),'flat sd',np.round(np.diag(flat_stats[-1])**.5,2))
        # Average windowed cross-power RG, RB, GB normalized by low frequencies, noise independent across channels.
        p64=F.unfold(x,64,stride=32)[0].T.reshape(-1,3,64,64)
        win=torch.hann_window(64,device='cuda');win=win[:,None]*win[None,:]
        fft=torch.fft.fft2((p64-p64.mean((2,3),keepdim=True))*win)
        power=(fft*fft[:,[1,2,0]].conj()).real.mean((0,1))
        f=torch.fft.fftfreq(64,device='cuda'); rad=(f[:,None]**2+f[None,:]**2).sqrt()
        bands=[power[(rad>=a)&(rad<a+.05)].mean() for a in np.arange(.05,.66,.05)]
        powers.append((torch.stack(bands)/bands[0]).cpu().numpy())
    print('noise cov',np.round(np.median(flat_stats,0),2))
    print('sigma by intensity',[[round(float(np.median([v for c,b,v in bins if c==j and b==k]))**.5,2) for k in range(8)] for j in range(3)])
    print('avg quantiles',np.round(np.mean(allq,0),1))
    for j in range(3):
        h=np.sum([a for c,a in channel_hist if c==j],axis=0)
        print('flat top peaks',sorted(enumerate(h),key=lambda a:-a[1])[:18])
    v=np.array(powers)
    print('crosspower dB',np.round(10*np.log10(np.maximum(1e-10,np.median(v,0))),2))
analyze(R.targets(),'target')
analyze([R.bicubic(x) for x in R.fit_hr(32)],'bicubic')

