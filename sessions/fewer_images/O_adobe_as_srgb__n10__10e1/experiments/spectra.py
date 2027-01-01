import torch, numpy as np, cv2, resolve as R
import torch.nn.functional as F
np.set_printoptions(suppress=True,precision=3,linewidth=170)
def stats(a):
 x=R.to_t(a)
 y=x[0]*.299+x[1]*.587+x[2]*.114
 n=48
 p=y.unfold(0,n,24).unfold(1,n,24).reshape(-1,n,n)
 win=torch.hann_window(n,device='cuda'); w=win[:,None]*win[None,:]
 p=p-(p*w).sum((1,2))[:,None,None]/w.sum()
 s=torch.fft.fft2(p*w).abs().square()
 f=torch.fft.fftfreq(n,device='cuda')
 fy,fx=torch.meshgrid(f,f,indexing='ij')
 r=(fy**2+fx**2).sqrt()
 # use signal-rich patches only
 low=s[:,(r>.04)&(r<=.12)].mean(1)
 high=s[:,(r>.15)&(r<=.45)].mean(1)
 keep=(high>high.quantile(.50))&(low>.1)
 s=s[keep]
 base=s[:,(r>.08)&(r<=.14)].mean(1)
 cols=[]
 for m in ((fx.abs()<.044),(fy.abs()<.044),((fy.abs()-fx.abs()).abs()<.05)):
  idx=torch.maximum(fy.abs(),fx.abs()) if len(cols)<2 else r
  cols.append(torch.stack([(s[:,(idx>=fr-.025)&(idx<fr+.025)&m].mean(1)/base).clamp_min(1e-9).log10().median() for fr in np.arange(.1,.601,.05) if ((idx>=fr-.025)&(idx<fr+.025)&m).any()]).cpu().numpy())
 return cols
def filt(x, sig):
 return cv2.GaussianBlur(x,(0,0),sig,borderType=cv2.BORDER_REFLECT)
def calc(xs):
 a=[stats(x) for x in xs]
 return [np.median(np.stack(b),0) for b in zip(*a)]
t=calc(R.targets()); print('target',t)
hrs=R.fit_hr(30)
b=[R.bicubic(x) for x in hrs]
for tag,imgs in [('bic',b),('bic+post.55',[filt(x,.55) for x in b]),('bic+pre2',[R.bicubic(filt(x,2)) for x in hrs]),('gauss3 decim',[cv2.resize(filt(x,3),None,fx=.25,fy=.25,interpolation=cv2.INTER_LINEAR) for x in hrs]),('area+pre2.6',[cv2.resize(filt(x,2.6),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA) for x in hrs])]:
 s=calc(imgs)
 print(tag, 'model-target', [a-b for a,b in zip(s,t)],flush=True)

