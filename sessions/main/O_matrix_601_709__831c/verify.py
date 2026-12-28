import numpy as np, torch
import torch.nn.functional as F
from pathlib import Path
import resolve as R
def optical_point(hr):
    # Pixel-centred sampled Gaussian with variance matched to Gaussian plus box.
    q=torch.arange(-9.5,10.,device='cuda');y,x=torch.meshgrid(q,q,indexing='ij')
    a=np.deg2rad(77.5);u=x*np.cos(a)+y*np.sin(a);v=-x*np.sin(a)+y*np.cos(a)
    k=torch.exp(-.5*(u.square()/(2.4**2+1.25)+v.square()/(1.1**2+1.25)))
    z=F.pad(R.to_t(hr)[:,None],(8,8,8,8),mode='reflect')
    return R.to_img(F.conv2d(z,(k/k.sum())[None,None],stride=4)[:,0])
def check(path):
    code=Path(__file__).with_name('degrade.py').read_text()
    funcs=[]
    for minor,theta in [(1.0,76.),(1.2,79.)]:
        ns={}
        exec(code.replace('minor / 1.10','minor / '+str(minor)).replace('deg2rad(77.5)','deg2rad('+str(theta)+')'),ns)
        funcs.append(ns['degrade'])
    funcs.append(optical_point)
    org=R.load().to(memory_format=torch.channels_last);net=R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(path,weights_only=True))
    results=[]
    for h in R.fit_hr()[38:]:
        h=h[:len(h)//8*8,:h.shape[1]//8*8]
        y,x=(len(h)//8-112)//2*8,(h.shape[1]//8-112)//2*8
        h=h[y:y+896,x:x+896]
        row=[]
        for f in funcs:
            z=R.to_t(f(h))[None]; row.append([R.psnr_y(n(z)[0],R.to_t(h)) for n in (org,net)])
        results.append(row)
    a=np.array(results);print('nearby narrow, wide, moment-matched point filter, original and adapted dB',a.mean(0).round(3),flush=True)



if __name__ == '__main__':
    check('submission/edited.pt')


