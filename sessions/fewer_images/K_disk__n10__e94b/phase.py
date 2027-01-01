import torch,numpy as np,resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=200)
def stats(a):
 # Complex phase of period-two power modulation: first differences (block strength)
 # and asymmetry of adjacent gradient correlation about an expected 8-HR boundary.
 x=R.to_t(a)*255;y=.299*x[0]+.587*x[1]+.114*x[2];rows=[]
 for z in (y,y.T):
  z=z[:z.shape[0]//16*16,:z.shape[1]//16*16].contiguous()
  z=z.unfold(0,16,16).unfold(1,16,16).reshape(-1,16,16)
  d=(z[:,:,1:]-z[:,:,:-1]);e=d.square().mean((1,2))
  # Include an equal number of paired samples and drop patches at quantization floor
  ev=d[:,:,2:14:2];od=d[:,:,3:15:2]; pre=d[:,:,1:13:2]
  re=(.5*(od.square()+pre.square())-ev.square()).mean((1,2))/(e+.01)
  im=(ev*(pre-od)).mean((1,2))/(e+.01)
  vv=[]
  for lo,hi in [(1,50),(50,5000)]:
   m=(e>=lo)&(e<hi)
   vv.extend([float(re[m].mean()),float(im[m].mean())] if m.any() else [np.nan,np.nan])
  rows.append(vv)
 return np.mean(rows,0)
def report(ims):
 a=np.array([stats(x) for x in ims]);print('mean',a.mean(0),'median',np.median(a,0),'image values',np.round(a,3))
print('target');report(R.targets());h=R.fit_hr(32)
for delta in [0,1,1.5,2,3]:
 axis=torch.arange(-6,10,device='cuda').float()-delta;r=(axis[:,None]**2+axis[None,:]**2).sqrt()
 k=(3.38+.5-r).clamp(0,1);k=k/k.sum()
 out=[R.to_img(F.conv2d(F.pad(R.to_t(a)[:,None],(6,6,6,6),'reflect'),k[None,None],stride=4)[:,0]) for a in h]
 print('center',delta);report(out)

