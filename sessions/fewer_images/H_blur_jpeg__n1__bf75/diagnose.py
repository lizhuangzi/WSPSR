import resolve as R
import torch as T, numpy as np, cv2
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=150)
a=R.targets()[0]
hs=R.fit_hr()
print("shape",a.shape,"hr", [h.shape[:2] for h in hs])
ref=R.profile([R.bicubic(h) for h in hs[:28]])
print("feature target, reference median 10 and 90 percentiles")
for k,v in R.profile([a]).items():print(k,v[0].round(3),np.percentile(ref[k],[50,10,90]).round(3))
x=R.to_t(a)*255
for j,c in enumerate(x):
 hist=T.bincount(c.round().long().flatten(),minlength=256).cpu().numpy()
 print("channel",j,"mean",float(c.mean()),"missing",np.where(hist==0)[0],"hist",hist.reshape(32,8).sum(1))
y=(x*T.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
for c in [y,x[0]-y,x[2]-y]:
 for ax in [c,c.T]:
  d=ax[:,1:]-ax[:,:-1]
  print('phase diff',np.array([float(d[:,i::8].abs().mean()) for i in range(8)]))
  dd=d[:,1:]-d[:,:-1]
  print('diff2 median',np.array([float(dd[:,i::8].abs().median()) for i in range(8)]))
 hi=c[1:-1,1:-1]-(c[:-2,1:-1]+c[2:,1:-1]+c[1:-1,:-2]+c[1:-1,2:])/4
 print('high quant',T.quantile(hi.abs().flatten(),T.tensor([0.,.05,.1,.25,.5,.75,.9,.99,1.],device='cuda')).cpu().numpy())
print('patches:')
for i in range(0,a.shape[0]-15,32):
 print([(round(float(y[i:i+32,j:j+32].mean())),round(float((y[i:i+32,j:j+32-1]-y[i:i+32,j+1:j+32]).abs().mean()),1)) for j in range(0,a.shape[1]-31,32)])
print('gpu',T.cuda.get_device_name(0),T.cuda.mem_get_info())
