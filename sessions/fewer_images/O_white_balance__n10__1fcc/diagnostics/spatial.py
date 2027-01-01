import torch, numpy as np, resolve as R, cv2
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=200)
def stats(im):
 y=R.to_t(im).mul(torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)*255
 p=y.unfold(0,32,16).unfold(1,32,16).reshape(-1,32,32)
 p=p[(p.std((1,2))>4)&(p.mean((1,2))>16)&(p.mean((1,2))<235)]
 win=torch.hann_window(32,device='cuda')
 P=torch.fft.fft2((p-p.mean((1,2),keepdim=True))*win[:,None]*win[None]).abs()**2
 f=torch.fft.fftfreq(32,device='cuda')
 a,b=torch.meshgrid(f.abs(),f.abs(),indexing='ij')
 rad=(a**2+b**2).sqrt()
 bands=[(rad>=l)&(rad<h) for l,h in [(0.06,.12),(.12,.20),(.20,.28),(.28,.36),(.36,.44),(.44,.50),(.5,.57),(.57,.64),(.64,.72)]]
 bands += [(a<.12)&(b>=.4),(b<.12)&(a>=.4),(a>=.4)&(b>=.4)]
 v=torch.stack([P[:,m].mean(1).clamp_min(.3).log10() for m in bands],1)
 v=(v-v[:,1:2]).median(0).values
 return v.cpu().numpy()
def make(h,mode):
 x=R.to_t(h)
 if mode=='area':return R.to_img(F.avg_pool2d(x,4,4))
 if mode=='linear':return R.to_img(F.avg_pool2d(x**2.2,4,4).pow(1/2.2))
 if mode=='aa':return R.bicubic(h)
 if mode=='lanczos':return cv2.resize(cv2.GaussianBlur(h,(0,0),1.3),None,fx=.25,fy=.25,interpolation=cv2.INTER_LANCZOS4)
 if mode=='blur':return R.bicubic(cv2.GaussianBlur(h,(0,0),.9))
def test(name,ims):
 p=np.stack([stats(a) for a in ims])
 print(name,p.mean(0),p.std(0)/len(p)**.5,flush=True)
 if name=='targets':print(p)
test('targets',R.targets())
hs=R.fit_hr(32)
for s in ['aa','area','linear','lanczos','blur']:test(s,[make(h,s) for h in hs])

