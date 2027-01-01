import resolve as R, torch, numpy as np
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for im in R.targets():
    a=R.to_t(im)
    w=torch.hann_window(48,device='cuda')
    z=a.unfold(1,48,24).unfold(2,48,24).reshape(3,-1,48,48)
    ft=torch.fft.fft2((z-z.mean((2,3),keepdim=True))*w*w[:,None])
    c=ft[[0,2]]*ft[[1,1]].conj()
    c=c.sum(1)/(ft.abs().square().sum(1)[[0,2]]*ft.abs().square().sum(1)[[1,1]]).sqrt().clamp_min(1e-20)
    print('peak',torch.fft.fftshift(torch.fft.ifft2(c).real,dim=(-1,-2))[:,22:27,22:27].cpu().numpy().round(2))
    for v in ft.abs().square().mean(1):
        print('dB diag mirrors',np.round([float(10*torch.log10(v[k-1:k+2,k-1:k+2].mean()/v[k-1:k+2,48-k-1:48-k+2].mean())) for k in [4,7,10,13,16,19,22]],1))

