import numpy as np,torch,cv2,resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=170)
a=R.targets()[0]
for reg in [a[:48],a[185:249,:65],a[175:249,455:],a[43:165,8:494],a]:
    c=R.to_t(reg)*255
    hp=c[:,1:-1,1:-1]-F.avg_pool2d(c,3,1)
    for j in range(3):
        z=hp[j]
        print('phase',reg.shape, j,[[round(float(z[y::4,x::4].square().mean()),3) for x in range(4)] for y in range(4)])
q=a[:48,:,0]
print("red sample",q[10:28,15:60])
# inspect darkest and brightest colors, their conditionally flat distributions
for c in range(3):
    print('boundary',c,np.bincount(a[:,:,c].ravel(),minlength=256)[:10],np.bincount(a[:,:,c].ravel(),minlength=256)[-10:])
# scan for an interpolator whose inverse produces an exceptionally integer-like or near-clipped black plane.
# Standard box/gauss/lanczos reconstruction may have different tails and zeros; measure high frequencies in sharpest irregular texture.
for tag,b in [('ref',a),('sky',a[:48]),('sphere',a[55:200,178:335]),('truss',a[206:335,185:327])]:
    if tag=='ref':continue
    v=R.to_t(b)*255
    q=v.unfold(1,32,8).unfold(2,32,8).reshape(3,-1,32,32)
    w=torch.hann_window(32,device='cuda');q=(q-q.mean((-2,-1),keepdim=True))*w[:,None]*w[None,:]
    p=torch.fft.fft2(q).abs().square().mean(1)
    p=(p+p.flip([1]))/2
    print(tag,"frequency plane g normalized log",torch.log10(p[1,1:17:2,1:17:2]/p[1,2,2]).cpu().numpy())

