import sys
sys.path.insert(0,'work')
from degrade import degrade
import numpy as np, torch, cv2, resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=170)
def summary(img):
 x=R.to_t(img); y=(.299*x[0]+.587*x[1]+.114*x[2])*255
 n=48
 p=y.unfold(0,n,24).unfold(1,n,24).reshape(-1,n,n)
 win=torch.hann_window(n,device='cuda');w=win[:,None]*win[None,:]
 s=torch.fft.fft2((p-(p*w).sum((1,2))[:,None,None]/w.sum())*w).abs().square()
 fy,fx=torch.meshgrid(torch.fft.fftfreq(n,device='cuda'),torch.fft.fftfreq(n,device='cuda'),indexing='ij')
 r=(fy**2+fx**2).sqrt()
 theta=torch.atan2(fy,fx)
 bins=[]
 for mask,fs in [(theta.mul(4).cos()>.65,[.12,.19,.26,.33,.4,.46,.485]),(theta.mul(4).cos()<-.65,[.12,.19,.26,.33,.4,.46,.5,.55,.60,.65])]:
  for f in fs:
   bins.append(s[:,mask&((r-f).abs()<.024)].mean(1).clamp_min(.1).log10())
 z=torch.stack(bins,1)
 score=s[:,(r>.12)&(r<.30)].mean(1)
 z=z[score>score.median()]
 z[:,:7]-=z[:,1:2].clone();z[:,7:]-=z[:,8:9].clone()
 return z.median(0).values.cpu().numpy()[[0,2,3,4,5,6,7,9,10,11,12,13,14,15,16]]
def rep(ims):return np.stack([summary(a) for a in ims])
def gaussian(hr,s):
 return cv2.resize(cv2.GaussianBlur(hr,(0,0),s),None,fx=.25,fy=.25,interpolation=cv2.INTER_CUBIC)
t=rep(R.targets());hs=R.fit_hr(36);bi=[R.bicubic(h) for h in hs]
allmodels={}
for tag,fun,values in [
 ('gauss',lambda h,b,s:gaussian(h,s),[2.22,2.32,2.42,2.52]),
 ('pre',lambda h,b,s:R.bicubic(cv2.GaussianBlur(h,(0,0),s)),[1.7,1.85,2.,2.15]),
 ('post',lambda h,b,s:cv2.GaussianBlur(b,(0,0),s),[.53,.56,.59,.62,.65]),
 ('area',lambda h,b,s:cv2.resize(cv2.GaussianBlur(h,(0,0),s),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),[1.9,2.,2.1,2.2])]:
 for val in values:
  allmodels[(tag,val)]=rep([fun(h,b,val) for h,b in zip(hs,bi)])
# Whiten by typical scene-to-scene variation; pooling all operators
# on identical HR prevents preferentially rewarding noisy estimates.
C=np.mean([np.cov(z.T) for z in allmodels.values()],0)
C=.87*C+.13*np.diag(np.diag(C))+np.eye(len(C))*.0001
inv=np.linalg.inv(C)
for k,z in allmodels.items():
 dif=t.mean(0)-z.mean(0)
 print(k, 'distance',round(float(dif@inv@dif),3),'rms',round(float((dif@dif/len(dif))**.5),3),'deltas',np.round(dif,2))

