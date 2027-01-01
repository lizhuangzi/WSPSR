import resolve as R
import numpy as np, torch, cv2
import torch.nn.functional as F
a=R.targets()[0]
x=R.to_t(a)*255
np.set_printoptions(precision=3,suppress=True,linewidth=150)
for i,j in [(8,8),(8,224),(192,16),(240,112),(80,215),(215,108),(270,260)]:
 z=x[:,i:i+32,j:j+32]
 print('region',i,j,'mean',z.mean((1,2)).tolist())
 for c in range(3):
  s=z[c]; y=s-F.avg_pool2d(F.pad(s[None,None],(2,2,2,2),mode='reflect'),5,1)[0,0]; y=y[2:-2,2:-2]
  print('hp std',round(float(y.std()),3),'cov',np.round([float((y[2:,2:]*y[2+dy:y.shape[0]+dy,2+dx:y.shape[1]+dx]).mean()/y.var()) for dy,dx in [(0,-1),(-1,0),(-1,-1),(0,-2)]],2))
 print(z[:,:3,:7].int().cpu().numpy())
# subpixel sample long edges via local straight fits: segment columns for slanted lines, normalized ESF
for box in [(102,123,70,172),(125,151,70,172),(144,225,100,182),(138,217,110,195),(155,285,44,120),(154,285,390,465),(99,125,338,419),(126,149,337,418)]:
 t,b,l,r=box; v=x[:,t:b,l:r].cpu().numpy().astype('float64')
 axis=1 if (r-l)>(b-t) else 2
 if axis==2:v=v.transpose(0,2,1)
 d=np.diff(v,axis=1); g=(d**2).sum(axis=0)**.5; ix=g.argmax(0)
 print('box',box,'edge idx',ix[::8])
 for c in range(3):
  z=v[c]; valid=(ix>=6)&(ix<z.shape[0]-7)
  seg=z[ix[valid,None]+np.arange(-5,7),np.where(valid)[0][:,None]]
  if len(seg):
   amp=seg[:,-2:].mean(1)-seg[:,:2].mean(1); use=abs(amp)>10
   if use.any():print(c,round(np.median(amp[use]),1),np.round(np.median((seg[use]-seg[use,:2].mean(1,keepdims=True))/amp[use,None],axis=0),2))
# quantization and intensity dependence of flat field noise
hp=x-F.avg_pool2d(F.pad(x[None],(1,1,1,1),mode='reflect'),3,1)[0]
for c in range(3):
 for val in [1,5,15,30,60,90,120,170,220]:
  m=(x[c,:45]>val-3)&(x[c,:45]<val+3)
  if m.sum()>40:print('sky',c,val,float(hp[c,:45][m].std()))

