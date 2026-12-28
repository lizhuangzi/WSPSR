import torch, numpy as np
import resolve as R
t=R.targets()
h=R.fit_hr(28)
b=[R.bicubic(i) for i in h]
print("sizes", [i.shape for i in t], [i.shape for i in h])
a,c=R.profile(t),R.profile(b)
for k in a:
 print(k, *(round(v,3) for v in [a[k].mean(), c[k].mean(), (a[k].mean()-c[k].mean())/np.sqrt(a[k].var()/20+c[k].var()/28+1e-10)]))
def more(imgs):
 hist=torch.zeros((3,256),device='cuda')
 vals=[]
 for i in imgs:
  x=R.to_t(i)*255
  for j in range(3): hist[j]+=x[j].round().long().flatten().bincount(minlength=256)
  y=x[0]*.299+x[1]*.587+x[2]*.114
  ds=[q.diff(dim=-1).abs() for q in [y,y.T,(x[0]-x[1]),(x[0]-x[1]).T]]
  vals.append([[float(d[:,p::8].mean()/d.mean()) for p in range(8)] for d in ds])
 print("phase grads",np.round(np.mean(vals,axis=0),3))
 for v in hist.cpu().numpy():
  print("missing",np.where(v==0)[0].tolist(),"head/tail",v[:20].astype(int),v[-20:].astype(int))
more(t);more(b)

