import torch,numpy as np,resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=200)
def spectra(a,p=24):
 x=R.to_t(a)*255
 z=x.unfold(1,p,p//2).unfold(2,p,p//2).reshape(3,-1,p,p)
 hann=torch.hann_window(p,device='cuda');win=hann[:,None]*hann
 m=(z*win).sum((-1,-2),keepdim=True)/win.sum()
 zz=torch.fft.fft2((z-m)*win)
 pow=zz.abs().square()
 # robust normalize each patch by midfreq to get representative spectra
 mid=pow[:,:,[2,3,0,0],[0,0,2,3]].mean(-1)
 mask=mid[1]>mid[1].quantile(.35)
 power=(pow[:,mask]/(mid[:,mask,None,None]+1e-8)).median(1).values.clamp_min(1e-12)
 print('horizontal vs vertical log10 at freq bins')
 print((power[:,0,2:p//2+1].log10()-power[:,2:p//2+1,0].log10()).cpu().numpy())
 print('x and y G',power[1,0,:p//2+1].log10().cpu().numpy(),power[1,:p//2+1,0].log10().cpu().numpy())
 # relative attenuation at extreme high frequencies across directions including diagonals
 zz=zz[:,mask]; pw=(zz.abs().square()/mid[:,mask,None,None].clamp_min(.01)).mean(1)
 print('spectra G even bins');print(pw[1,::2,::2].log10().cpu().numpy())
a=R.targets()[0]
for name,sl in [('whole',a),('sky',a[:54]),('objects',a[55:170]),('rod',a[170:320,195:305])]:
 print(name);spectra(sl)
