import numpy as np,torch,resolve as R
import torch.nn.functional as F
from adapt import gpu_bytes,psnr_error
b=R.load().to(memory_format=torch.channels_last)
e=R.load().to(memory_format=torch.channels_last);e.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
sc=[]
for im in R.fit_hr()[38:]:
    h,w=im.shape[:2];y=(h-640)//2;x=(w-640)//2
    a=R.to_t(im[y:y+640,x:x+640])
    g=F.avg_pool2d(F.pad(a[None],[3]*4,mode='reflect'),7,1)[0]
    lin=.299*g[0]+.587*g[1]+.114*g[2]
    bands=(lin*6).round()/6
    row=[]
    for z in [a,(g+(bands-lin)[None]).clamp(0,1),bands[None].expand(3,-1,-1)]:
        hr=R.to_img(z);gt=R.to_t(hr)[None]
        lr=R.to_t(R.bicubic(hr))[None].contiguous(memory_format=torch.channels_last)
        for net in (b,e):
            with torch.autocast('cuda',dtype=torch.float16):
                out=net(lr).float()
            row.append(float(10*torch.log10(255**2/psnr_error(out[:,:,12:-12,12:-12],gt[:,:,12:-12,12:-12]))))
    sc.append(row)
s=np.array(sc);print('clean crop photo,color poster,gray bands gains',np.round(s[:,1::2]-s[:,::2],3),'mean',np.mean(s[:,1::2]-s[:,::2],0))

