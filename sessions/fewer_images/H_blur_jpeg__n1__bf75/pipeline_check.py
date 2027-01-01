import cv2,torch,numpy as np
import resolve as R
from degrade import degrade
np.set_printoptions(precision=3,linewidth=130,suppress=True)
cv2.setNumThreads(1)
a=R.targets()[0]
def luma(im):
 return cv2.cvtColor(im,cv2.COLOR_RGB2YCrCb)[:,:,0]
def jpeg(im,q=41):
 return cv2.imdecode(cv2.imencode('.jpg',im[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,q])[1],1)[:,:,::-1].copy()
# Check entire luminance quantization table over unclipped blocks together.
def quality(im):
 t=R.to_t(im)*255
 b=lambda x:x.unfold(0,8,8).unfold(1,8,8).flatten(0,1)
 mask=(b(t.amin(0)).amin((1,2))>2)&(b(t.amax(0)).amax((1,2))<253)
 y=(t*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
 d=torch.cos(torch.arange(8,device='cuda')[:,None]*(torch.arange(8,device='cuda')[None,:]*2+1)*np.pi/16)/2
 d[0]/=2**.5
 h=d@b(y-128)[mask]@d.T
 base=torch.tensor([[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],[14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],[18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],[49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]],device='cuda')
 scores=[]
 for q in range(25,61):
  tab=((base*(5000//q if q<50 else 200-2*q)+50)//100).clamp(1,255)
  sel=(h.abs()>8)
  err=(h-(h/tab).round()*tab).abs()[sel]
  scores.append((float(err.clamp_max(8).mean()),q))
 print('best table absolute errors',sorted(scores)[:6])
def edges(im):
 y=luma(im)
 lines=cv2.createLineSegmentDetector().detect(y)[0]
 if lines is None:return []
 out=[]
 for x1,y1,x2,y2 in lines[:,0]:
  length=np.hypot(x2-x1,y2-y1)
  if length<13:continue
  nx,ny=(y2-y1)/length,(x1-x2)/length
  t=np.linspace(.2,.8,20)[:,None]
  s=np.linspace(-4,4,65)[None,:]
  p=cv2.remap(y.astype(np.float32),np.float32(x1+(x2-x1)*t+nx*s),np.float32(y1+(y2-y1)*t+ny*s),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
  lo,hi=p[:,:9].mean(),p[:,-9:].mean()
  if abs(hi-lo)<30 or max(p[:,:9].std(),p[:,-9:].std())>.14*abs(hi-lo):continue
  prof=(p.mean(0)-lo)/(hi-lo)
  for level in [.1,.5,.9]:
   if (prof<level).all():break
  else:
   crossings=np.interp([.1,.5,.9],np.maximum.accumulate(prof),s[0])
   if abs(crossings[1])<1.2:out.append(crossings[2]-crossings[0])
 return out
quality(a)
print('target edges',len(edges(a)),np.percentile(edges(a),[10,25,50,75,90]))
hs=R.fit_hr(28)
data={k:[] for k in ['bicubic','blur','area','point']}
profiles={k:[] for k in data}
for i,h in enumerate(hs):
 h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
 low=R.bicubic(h)
 for k,img in [('bicubic',jpeg(low)),('blur',jpeg(cv2.GaussianBlur(low,(5,5),.72))),('area',jpeg(cv2.resize(h,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA))),('point',jpeg(cv2.resize(h,None,fx=.25,fy=.25,interpolation=cv2.INTER_CUBIC)))]:
  data[k]+=edges(img)
  profiles[k].append(R._one(img))
 if i==0:
  print('degrade vs bicubic+jpeg max',abs(degrade(h).astype(int)-jpeg(low).astype(int)).max())
for k,v in data.items():
 print(k,'edges',len(v),np.percentile(v,[10,25,50,75,90]))
 for name in ['lum_spectrum_2','lum_spectrum_4','lum_spectrum_6','fine_noise','fine_kurtosis']:
  print(name,np.percentile([p[name] for p in profiles[k]],[10,50,90]))

