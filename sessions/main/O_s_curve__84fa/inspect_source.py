import resolve as R
import torch, numpy as np
import torch.nn.functional as F
import os
torch.set_num_threads(1)
net=R.load()
R.save(net,'submission/edited.pt')
targets=R.targets()
hrs=R.fit_hr()
print('GPU',torch.cuda.get_device_name(), 'targets',[x.shape[:2] for x in targets],'generic',[x.shape[:2] for x in hrs],flush=True)
def stats(imgs):
    hists=torch.zeros(3,256,device='cuda')
    for i,im in enumerate(imgs):
        x=R.to_t(im)*255
        hist=torch.stack([v.round().long().flatten().bincount(minlength=256) for v in x])
        hists+=hist
        y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
        diff=(y[:,1:]-y[:,:-1]).abs()
        phase=[round(float(diff[:,j::8].mean()),2) for j in range(8)]
        print(i,'minmax',[(int(v.min()),int(v.max())) for v in x],'mean',x.mean((1,2)).round().tolist(),'grid',phase,'levels',hist.bool().sum(1).tolist())
    print('missing',[(v==0).nonzero().flatten().tolist() for v in hists])
    print('hist', torch.round(10000*hists.sum(0)/hists.sum()).int().tolist())
stats(targets)
p=R.profile(targets)
b=R.profile([R.bicubic(h) for h in hrs[:30]])
for k,v in p.items():
    u=b[k]
    print(k, *(round(q,3) for q in (v.mean(),v.std(),u.mean(),u.std(),(v.mean()-u.mean())/(v.var()/len(v)+u.var()/len(u)+1e-10)**.5)))

