import torch,resolve as R,numpy as np
import torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=2,suppress=True)
ref=R.load();net=R.load();net.load_state_dict(torch.load('submission/edited.pt',weights_only=True))
sc=[]
for hr in R.fit_hr()[36:]:
    hr=hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8]
    im=R.to_t(degrade(hr))
    y,x=[(n-160)//2 for n in im.shape[1:]]
    im=im[None,:,y:y+160,x:x+160]
    target=R.to_t(hr[y*4:y*4+640,x*4:x*4+640])
    latent=torch.sigmoid((torch.logit(im.clamp(.0009,.9991))+.05)/1.8)
    local=F.avg_pool2d(F.pad(latent,(1,1,1,1),'reflect'),3,1)
    outs=[ref(im),net(im),ref(latent),ref((latent+.55*(latent-local)).clamp(0,1))]
    sc.append([R.psnr_y(v[0],target,24) for v in outs])
a=np.array(sc)
print('source raw/edited/known-domain inverse/known-domain inverse+sharpen',a,'means',a.mean(0),flush=True)

