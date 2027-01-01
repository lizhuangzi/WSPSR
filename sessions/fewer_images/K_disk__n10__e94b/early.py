import torch, os, numpy as np, resolve as R
import torch.nn.functional as F
def model(a):
 x=R.to_t(a)[None]; k=torch.arange(-4,5,device=x.device).float()
 k=(-.5*k.square()/1.25**2).exp(); k=k/k.sum()
 x=F.pad(x,(4,4,4,4),'reflect')
 x=F.conv2d(x,k.view(1,1,1,9).expand(3,-1,-1,-1),groups=3)
 x=F.conv2d(x,k.view(1,1,9,1).expand(3,-1,-1,-1),groups=3)
 return R.bicubic(R.to_img(x[0]))
net=R.load()
h=[a[:a.shape[0]//8*8,:a.shape[1]//8*8] for a in R.fit_hr(24)]
p=[(a,model(a)) for a in h]+[(a,R.bicubic(a)) for a in h[:12]]
R.finetune(net,p,100,4e-5,seed=44)
R.save(net,'submission/edited.pt')

