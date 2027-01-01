import numpy as np
import torch, cv2
import resolve as R
import adapt
from degrade import degrade

def jpeg(a):
    buf=cv2.imencode(".jpg",a[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,61])[1]
    return cv2.cvtColor(cv2.imdecode(buf,1),cv2.COLOR_BGR2RGB)

def variants(h, idx):
    b=R.bicubic(h)
    rng=np.random.default_rng(350+idx)
    z=rng.standard_normal(b.shape,dtype=np.float32)
    mono=rng.standard_normal((*b.shape[:2],1),dtype=np.float32)
    models=[(b,0),(b,4*z),(b,9*z),(b,5*mono),
            (cv2.resize(h,(b.shape[1],b.shape[0]),interpolation=cv2.INTER_AREA),7*z)]
    return [degrade(h)]+[jpeg(np.rint(a.astype(np.float32)+n).clip(0,255).astype(np.uint8)) for a,n in models]

adapt.setup()
net=R.load().to(memory_format=torch.channels_last)
ref=R.load().to(memory_format=torch.channels_last)
net.load_state_dict(torch.load(adapt.OUT,weights_only=True,map_location="cpu"))
res=[]
for i,h in enumerate(R.fit_hr()[40:]):
    h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
    variants_lr=variants(h,i)
    rng=np.random.RandomState(4390+i)
    a=variants_lr[0]
    scores=[]
    for _ in range(8):
        r=rng.randint(a.shape[0]-96+1)
        c=rng.randint(a.shape[1]-96+1)
        y=R.to_t(h[4*r:4*(r+96),4*c:4*(c+96)])
        x=torch.stack([R.to_t(v[r:r+96,c:c+96]) for v in variants_lr])
        p,q=ref(x),net(x)
        scores.append([[R.psnr_y(u,y,border=16),R.psnr_y(v,y,border=16)] for u,v in zip(p,q)])
    # Equal-size crops. Pool squared errors before taking log so an exactly
    # reconstructed constant crop contributes zero error and a finite weight.
    relative_mse = np.power(10., -np.asarray(scores)/10.)
    res.append(-10*np.log10(relative_mse.mean(axis=0)))
res=np.array(res)
print('true model, JPEG only, iid 4, iid 9, gray 5, area iid 7')
print('means base/edited',res.mean(0).round(3),'gains',np.mean(res[:,:,1]-res[:,:,0],axis=0).round(3))
print('medians of gains',np.median(res[:,:,1]-res[:,:,0],axis=0).round(3))
