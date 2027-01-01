import torch,numpy as np,cv2
import resolve as R
np.set_printoptions(precision=2,linewidth=180,suppress=True)
gs=np.arange(.60,1.681,.04)
def estimates(im):
 x=R.to_t(im)
 p=x.unfold(1,9,5).unfold(2,9,5).permute(1,2,0,3,4).reshape(-1,3,81)*255
 p=p[(p.std(-1).amax(-1)>10)&(p.amin((1,2))>1)&(p.amax((1,2))<254)]
 allres=[]
 for v in p.split(1024):
  if len(v)==0:continue
  row=torch.arange(len(v),device='cuda')
  ch=v.std(-1).argmax(-1)
  errors=[]
  for g in gs:
   power=1/g
   u=(v/255).pow(power)
   z=u[row,ch][:,None,:]
   # in the original quantization units, including error in the primary channel
   wt=(v/v.mean(-1,keepdim=True)).pow(2*(1-power))
   wt=wt/wt.sum(-1,keepdim=True)
   zm=(wt*z).sum(-1,keepdim=True)
   um=(wt*u).sum(-1,keepdim=True)
   slope=(wt*(z-zm)*(u-um)).sum(-1,keepdim=True)/(wt*(z-zm).square()).sum(-1,keepdim=True).clamp_min(1e-12)
   pred=((z-zm)*slope+um).clamp_min(1e-8).pow(g)*255
   errors.append((pred-v).square().mean((1,2)))
  e=torch.stack(errors,1)
  mn,ix=e.min(1)
  # local curvature of cost gives sensitivity. Convert residual-to-curvature into an approximate ambiguity.
  curv=((e[:,23]-2*e[:,14]+e[:,5])/(.36**2)/2).clamp_min(0)
  allres.append(torch.stack([mn.sqrt(),torch.as_tensor(gs,device='cuda')[ix],curv.sqrt()],1))
 return torch.cat(allres).cpu().numpy() if allres else np.empty((0,3))
def report(lab,ims):
 vals=[estimates(im) for im in ims]
 print(lab)
 for strength,maxerr in [(1.,3.),(1.5,2.),(2.,1.5),(.6,1.)]:
  rows=[v[(v[:,0]<maxerr)&(v[:,2]>strength),1] for v in vals]
  p=np.concatenate(rows)
  print('selections',strength,maxerr,'n',len(p),'hist',np.histogram(p,bins=np.arange(.58,1.80,.12))[0],'per-image medians',[round(np.median(r),2) if len(r)>4 else None for r in rows],flush=True)
yy,xx=np.mgrid[-7:9,-7:9]-.5;t=np.deg2rad(22)
k=np.exp(-.5*(((xx*np.cos(t)+yy*np.sin(t))/2.02)**2+((yy*np.cos(t)-xx*np.sin(t))/1.35)**2))
def mod(h,g):
 a=cv2.filter2D(h.astype(np.float32),-1,k/k.sum())[2::4,2::4]
 return np.round(255*(a.clip(0,255)/255)**g).astype(np.uint8)
hs=R.fit_hr(30)
report('target',R.targets())
for g in [1.,1.22,1.45]:
 report(g,[mod(h,g) for h in hs])


