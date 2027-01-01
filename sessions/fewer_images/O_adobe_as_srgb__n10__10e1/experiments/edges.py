import resolve as R, numpy as np, torch, cv2
import torch.nn.functional as F
np.set_printoptions(precision=3,linewidth=160,suppress=True)
def blur(x,s): return cv2.GaussianBlur(x,(0,0),s,borderType=cv2.BORDER_REFLECT)
def metrics(a):
 x=R.to_t(a); y=(.299*x[0]+.587*x[1]+.114*x[2])*255
 lines=[]
 for v in [y,y.T]:
  # roughly axis-normal isolated steps with stable nearby end levels
  s=v.unfold(1,12,1)
  lo=s[:,:,:3].mean(2); hi=s[:,:,-3:].mean(2); contrast=hi-lo
  mid=(s[:,:,5]+s[:,:,6])*.5
  idx=(contrast.abs()>30)&((s[:,:,:3]-lo[:,:,None]).abs().amax(2)<contrast.abs()*.045)&((s[:,:,-3:]-hi[:,:,None]).abs().amax(2)<contrast.abs()*.045)&(((mid-lo)/contrast-.5).abs()<.19)
  ss=(s[idx]-lo[idx][:,None])/contrast[idx][:,None]
  ss=ss[ss[:,6]-ss[:,5]>=((ss[:,1:]-ss[:,:-1]).max(1).values-.00001)]
  if len(ss): lines.append(torch.cat([ss,1-ss.flip([1])]))
 if not lines: return np.full(8,np.nan)
 z=torch.cat(lines)
 slope=z[:,6]-z[:,5]
 return torch.cat((torch.quantile(slope,torch.tensor([.5,.8,.95,.99],device='cuda')), z[slope>=slope.quantile(.9)].mean(0)[2:6])).cpu().numpy()
hrs=R.fit_hr(24); bic=[R.bicubic(x) for x in hrs]
def report(k,xs):
 z=np.stack([metrics(x) for x in xs]); print(k,np.nanmedian(z,axis=0),'by image',z[:,2],flush=True)
report('target',R.targets()); report('bic',bic)
for s in [1.5,2.,2.4,2.8]:
 report('pre '+str(s),[R.bicubic(blur(x,s)) for x in hrs])
for s in [.55,.70,.85]:
 report('post '+str(s),[blur(x,s) for x in bic])

