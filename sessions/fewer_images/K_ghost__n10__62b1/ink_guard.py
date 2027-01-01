import numpy as np,torch,resolve as R
import torch.nn.functional as F
from adapt import psnr_error
b=R.load().to(memory_format=torch.channels_last);e=R.load().to(memory_format=torch.channels_last)
e.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
rows=[]
for im in R.fit_hr()[38:]:
    h,w=im.shape[:2];y=(h-704)//2;x=(w-704)//2
    q=R.to_t(im[y:y+704,x:x+704])
    y=(q[0]*.299+q[1]*.587+q[2]*.114)[None,None]
    y=F.avg_pool2d(F.pad(y,[5]*4,mode='reflect'),11,1)
    region=torch.floor(y*5)
    edge=F.max_pool2d(region,3,1,1)>region
    row=[]
    for wid in (1,3,7):
        ink=F.max_pool2d(edge.float(),wid,1,wid//2)[0,0]
        truth=(.96-.9*ink)[None].expand(3,-1,-1)
        h=R.to_img(truth);gt=R.to_t(h)[None]
        lr=R.to_t(R.bicubic(h))[None].contiguous(memory_format=torch.channels_last)
        for net in (b,e):
            with torch.autocast('cuda',dtype=torch.float16):out=net(lr).float()
            row.append(float(10*torch.log10(255**2/psnr_error(out[:,:,12:-12,12:-12],gt[:,:,12:-12,12:-12]))))
    rows.append(row)
d=np.array(rows)[:,1::2]-np.array(rows)[:,::2]
print('bicubic contour stress, fine to thick',np.round(d,2),'means',d.mean(0))

