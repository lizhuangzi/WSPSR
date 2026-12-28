import torch, numpy as np, resolve as R
np.set_printoptions(precision=2,suppress=True,linewidth=160)
hrs=R.fit_hr()
t=R.targets()
b=[R.bicubic(a) for a in hrs[:30]]
print('hr sizes', [a.shape[:2] for a in hrs], 'target', [a.shape[:2] for a in t])
for group,imgs in [('target',t),('basic',b)]:
    p=R.profile(imgs)
    print(group)
    for k,v in p.items(): print(k,np.round([np.mean(v),np.std(v),np.min(v),np.max(v)],3))
    hists=[]; blocks=[]; ends=[]; slope=[]; cv=[]
    for a in imgs:
        x=R.to_t(a)*255
        h=torch.stack([torch.bincount(u.flatten().round().long(),minlength=256) for u in x])
        hists.append(h.cpu().numpy())
        ends.append([a.min(),a.max(),*(h>0).sum(1).tolist()])
        z=x.mean(0)
        col=(z[:,1:]-z[:,:-1]).abs()
        blocks.append([col[:,j::8].mean().item() for j in range(8)])
        cv.append(x.mean((1,2)).tolist())
    h=np.sum(hists,0)
    print('ends',ends,'missing levels per channel',[np.where(c==0)[0] for c in h])
    print('histogram',h.sum(0))
    print('block',np.mean(np.array(blocks)/np.mean(blocks,axis=1,keepdims=True),0),'RGB',np.mean(cv,0))
print('device',torch.cuda.get_device_name(0))

