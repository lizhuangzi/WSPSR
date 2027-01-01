import torch, numpy as np, cv2
import resolve as R
np.set_printoptions(precision=3,linewidth=160,suppress=True)
def spec(im):
 x=R.to_t(im).mean(0)
 sz=48
 p=x.unfold(0,sz,24).unfold(1,sz,24).reshape(-1,sz,sz)
 w=torch.hann_window(sz,device='cuda')
 f=torch.fft.fftfreq(sz,device='cuda')
 fy,fx=torch.meshgrid(f,f,indexing='ij')
 a=torch.fft.fft2((p-p.mean((-1,-2),keepdim=True))*w*w[:,None]).abs().square()
 ang=torch.atan2(fy,fx)
 r=(fx**2+fy**2).sqrt()
 powers=[]
 for dg in range(0,180,15):
  sec=(ang-dg*np.pi/180).cos().abs()>np.cos(12*np.pi/180)
  v=torch.stack([a[:,sec&(r>=lo)&(r<hi)].mean(-1) for lo,hi in [(.12,.22),(.235,.325),(.335,.425),(.435,.50)]],-1)
  select=(p.std((-1,-2))>.025)&(v[:,0]>.015)
  powers.append(torch.log10((v[select]+.00001)/(v[select,:1]+.00001)).median(0).values)
 return torch.stack(powers).cpu().numpy()[:,1:]
def summary(k,ims):
 a=np.stack([spec(im) for im in ims])
 print(k,a.mean(0).T)
 print('horizontal - vertical high',np.round(a[:,0,-1]-a[:,6,-1],2))
 return a.mean(0)
hs=R.fit_hr(36)
t=summary('target',R.targets())
for lab,ims in [('bicubic',[R.bicubic(h) for h in hs]),('area',[cv2.resize(h,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA) for h in hs])]:
 b=summary(lab,ims)
 print('target minus',lab,(t-b).T)

