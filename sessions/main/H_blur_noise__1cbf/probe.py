import resolve as R, numpy as np, torch, os
import torch.nn.functional as F
os.makedirs('submission',exist_ok=True)
R.save(R.load(),'submission/edited.pt')
t=R.targets()
h=R.fit_hr(20)
b=[R.bicubic(x) for x in h]
print('gpu',torch.cuda.get_device_name(),flush=True)
for label,imgs in [('target',t),('bicubic',b)]:
    print(label, [(x.shape[:2]) for x in imgs])
    p=R.profile(imgs)
    for k,v in p.items():
        print(k, np.round([v.mean(),v.std(),np.median(v)],3))
    hist=torch.stack([torch.stack([torch.bincount(torch.as_tensor(x,device='cuda')[...,j].flatten().long(),minlength=256) for j in range(3)]) for x in imgs])
    print('hist missing',torch.where(hist.sum((0,1))==0)[0].tolist())
    print('hist per channel 0:32',hist.sum(0)[:,:32].tolist(),'224:256',hist.sum(0)[:,224:].tolist())
    print('grey summaries')
    for i,x in enumerate(imgs[:5]):
        c=R.to_t(x)*255
        print(i,torch.quantile(c.flatten(1),torch.tensor([0.,.01,.1,.5,.9,.99,1.],device='cuda'),dim=1).round().int().tolist())
    vals=[]
    for x in imgs:
        c=R.to_t(x)*255
        vals.append([[(c[:,a::8,8:]-c[:,a::8,7:-1]).abs().mean().item() for a in range(8)],[(c[:,:,a+8::8]-c[:,:,a+7:-1:8]).abs().mean().item() for a in range(8)]])
    print('gradphases',np.round(np.mean(vals,axis=0),2))

