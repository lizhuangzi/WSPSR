import cv2, numpy as np, torch
import resolve as R
from degrade import degrade
ts=R.targets()
gs=[h for i,h in enumerate(R.fit_hr()) if i%4!=3]
ims=[degrade(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in gs]
def profile(group):
    ls=[]
    for img in group:
        x=R.to_t(img)
        y=x[0]*.299+x[1]*.587+x[2]*.114
        q=torch.quantile(y.flatten(),y.new_tensor([.01,.05,.25,.5,.75,.95,.99]))
        ls.append(np.r_[q.cpu().numpy(),float(y.mean()),float((x==0).float().mean()),float((x>.995).float().mean())])
    a=np.array(ls)
    print('quantiles means and standard errors',np.round(a.mean(0),3),np.round(a.std(0)/len(ls)**.5,3),'means',np.round(a[:,7],2))
print('target')
profile(ts)
print('model hr')
profile(ims)
pt,pm,pb=R.profile(ts),R.profile(ims),R.profile([R.bicubic(h) for h in gs])
for k in pt:
    t,m,b=pt[k],pm[k],pb[k]
    print(k,round(t.mean(),3),round(m.mean(),3),round(b.mean(),3),'z',round((t.mean()-m.mean())/np.sqrt(t.var(ddof=1)/len(t)+m.var(ddof=1)/len(m)+1e-10),2))
tiles=[]
for img in ts:
    a=R.to_t(img)[None]
    m=torch.nn.functional.interpolate(a,size=(144,190),mode='area')
    tiles.append(R.to_img(m[0]))
cv2.imwrite('work/targets_small.jpg',np.concatenate([np.concatenate(tiles[:5],axis=1),np.concatenate(tiles[5:],axis=1)])[:,:,::-1])
