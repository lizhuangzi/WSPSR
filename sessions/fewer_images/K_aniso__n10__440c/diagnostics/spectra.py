import numpy as np,torch,cv2
import torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=2,linewidth=160,suppress=True)
hs=R.fit_hr(32); ts=R.targets()
def profile(im):
 x=R.to_t(im).mean(0)
 p=x.unfold(0,32,16).unfold(1,32,16).reshape(-1,32,32)
 w=torch.hann_window(32,device='cuda')
 f=torch.fft.fftfreq(32,device='cuda').abs()
 u,v=torch.meshgrid(f,f,indexing='ij')
 a=torch.fft.fft2((p-p.mean((-1,-2),keepdim=True))*w*w[:,None]).abs().square()
 out=[]
 for ang in [False, True]:
  if ang: a=a.transpose(-2,-1)
  vals=torch.stack([a[:,(u>=lo)&(u<lo+.105)&(v<=.105)].mean(-1) for lo in [.05,.18,.31,.43]],-1)
  out.append(torch.log10((vals+.0001)/(vals[:,:1]+.0001)))
 diag=torch.stack([a[:,(u>=lo)&(u<lo+.105)&(v>=lo)&(v<lo+.105)].mean(-1) for lo in [.05,.18,.31,.43]],-1)
 out.append(torch.log10((diag+.0001)/(diag[:,:1]+.0001)))
 selected=p.std((-2,-1))>.015
 return torch.cat(out,1)[selected].median(0).values.cpu().numpy().reshape(3,4)[:,1:]
for key in ['target','bicubic','area','gauss1.6','gauss2','triangle','bic+blur','lin','lanczos']:
 if key=='target': ims=ts
 elif key=='bicubic': ims=[R.bicubic(h) for h in hs]
 elif key=='bic+blur': ims=[cv2.GaussianBlur(R.bicubic(h),(5,5),.55) for h in hs]
 elif key in ['gauss1.6','gauss2']: ims=[cv2.resize(cv2.GaussianBlur(h,(0,0),1.6 if key.endswith('6') else 2.),None,fx=.25,fy=.25,interpolation=cv2.INTER_LINEAR) for h in hs]
 elif key=='triangle': ims=[R.to_img(F.interpolate(R.to_t(h)[None],scale_factor=.25,mode='bilinear',align_corners=False,antialias=True)[0]) for h in hs]
 else: ims=[cv2.resize(h,None,fx=.25,fy=.25,interpolation={'area':cv2.INTER_AREA,'lin':cv2.INTER_LINEAR,'lanczos':cv2.INTER_LANCZOS4}[key]) for h in hs]
 features=np.stack([profile(im) for im in ims])
 print(key,'mean',features.mean(0),'std',features.std(0))
 if key=='target': print(features)

