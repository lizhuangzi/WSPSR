import resolve as R
import torch, numpy as np
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=150)
def reg(im):
    x=R.to_t(im)[None]*255
    pool=F.avg_pool2d(F.pad(x,(2,2,2,2),mode='reflect'),5,1)
    a=(x-pool)[0,:,8:-8,8:-8]; h,w=a.shape[1:]
    win=torch.hann_window(h,device='cuda')[:,None]*torch.hann_window(w,device='cuda')
    f=torch.fft.fft2(a*win)
    for i,j in [(0,1),(2,1)]:
        p=f[i]*f[j].conj()
        peak=torch.fft.fftshift(torch.fft.ifft2(p/(p.abs()+1.e-8)).real)
        d=peak[h//2-6:h//2+7,w//2-6:w//2+7]
        off=np.array(np.unravel_index(int(d.argmax()),d.shape))-6
        corr=torch.fft.fftshift(torch.fft.ifft2(p).real)/((f[i].abs().square().mean()*f[j].abs().square().mean()).sqrt())
        z=corr[h//2-6:h//2+7,w//2-6:w//2+7]
        pos=np.array(np.unravel_index(int(z.argmax()),z.shape))-6
        print(i,off,round(float(d.max()),3),pos,round(float(z.max()),3),end='; ')
    print()
for i,im in enumerate(R.targets()):
    print(i,end=' ');reg(im)
    if i in [0,1,2,4]:
        print('corners',im[:3,:5].tolist(),im[-3:,-3:].tolist())
        x=R.to_t(im)[None]*255
        a=x-F.avg_pool2d(F.pad(x,(1,1,1,1),'reflect'),3,1)
        q=F.avg_pool2d(a.square(),8,8)[0].flatten(1)
        print('hp rms quantiles',torch.quantile(q.sqrt(),torch.tensor([0.,.02,.1,.3,.5,.9],device='cuda'),dim=1).T.cpu().numpy())
h=R.fit_hr(1)[0];print('ordinary'); reg(R.bicubic(h))
print(torch.cuda.get_device_name(),torch.cuda.get_device_properties(0).total_memory)

