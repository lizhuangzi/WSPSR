import numpy as np,torch,torch.nn.functional as F,cv2
import resolve as R
def thumb(a):
    x=R.to_t(a)[None]
    return R.to_img(F.interpolate(x,size=(150,210),mode='bilinear',align_corners=False,antialias=True)[0])
images=[thumb(a) for a in R.targets()]
cv2.imwrite('scene_check.jpg',np.vstack([np.hstack(images[:5]),np.hstack(images[5:])])[:,:,::-1])
from degrade import degrade
for name,imgs in [('target',R.targets()),('generic',[degrade(a) for a in R.fit_hr(38)])]:
    stats=[]
    for a in imgs:
        x=R.to_t(a)
        y=.299*x[0]+.587*x[1]+.114*x[2]
        h,w=y.shape
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device='cuda'),torch.linspace(-1,1,w,device='cuda'),indexing='ij')
        r=(xx.square()+yy.square()).sqrt()
        # Per-ring upper envelopes are more robust to subject placement than raw means.
        stats.append([[float(z) for z in torch.quantile(y[mask],torch.tensor([.5,.95,.99,.999],device='cuda'))]
                      for mask in [r<.45,(r>.6)&(r<.85),r>1.08]])
    s=np.array(stats)
    print(name,'ring quantiles mean x255',np.round(s.mean(0)*255,1))
    print('outer-center 99th by image',np.round((s[:,2,2]-s[:,0,2])*255,1))
