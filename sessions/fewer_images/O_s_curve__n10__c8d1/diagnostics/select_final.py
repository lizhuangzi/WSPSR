"""Select a checkpoint blend with whole-image ordinary and smooth-input margins."""
import torch, numpy as np, resolve as R
import torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=3,suppress=True)
hr=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for h in R.fit_hr()[36:]]
rows=[]
for h in hr:
    source=R.to_t(degrade(h))[None]
    bc=R.to_t(R.bicubic(h))[None]
    y,x=[(n-128)//2 for n in source.shape[-2:]]
    H=R.to_t(h)
    cy,cx=h.shape[0]//2-384,h.shape[1]//2-384
    tile=H[None,:,cy:cy+768,cx:cx+768]
    k=torch.arange(-8,9,device='cuda');k=torch.exp(-.5*(k/1.5).square());k=k/k.sum()
    sm=F.conv2d(F.pad(tile,(8,8,8,8),'reflect'),(k[:,None]*k)[None,None].expand(3,1,-1,-1),groups=3)
    soft=R.to_img((.1+.78*sm)[0])
    rows.append((bc,H,source[:,:,y:y+128,x:x+128],H[:,4*y:4*y+512,4*x:4*x+512],R.to_t(R.bicubic(soft))[None],R.to_t(soft)))
ts=[]
for im in R.targets():
    y,x=[(n-112)//2 for n in im.shape[:2]]
    ts.append(R.to_t(im[y:y+112,x:x+112])[None])
def measure(net):
    vals=[]
    for bic,h,src,ref,soft,sref in rows:
        vals.append([R.psnr_y(net(bic)[0],h),R.psnr_y(net(src)[0],ref,24),R.psnr_y(net(soft)[0],sref)])
    cycles=[R.psnr_y(R.to_t(degrade(R.to_img(net(t)[0]))),t[0],6) for t in ts]
    return np.array(vals),np.mean(cycles)
net=R.load()
base,_=measure(net)
last=torch.load('submission/edited.pt',map_location='cuda',weights_only=True)
prev=torch.load('work/step8600.pt',map_location='cuda',weights_only=True)
guard=torch.load('work/guard.pt',map_location='cuda',weights_only=True)
def apply(which,frac):
    net.load_state_dict(last if which=='last' else prev)
    for n,p in net.named_parameters():p.data.lerp_(guard[n],frac)
best=None
for which,frac in [('last',0.),('last',.25),('last',.50),('last',.75),('last',1.),('prev',.35)]:
    apply(which,frac)
    a,cycle=measure(net);d=a-base
    ok=d[:,0].mean()>-.70 and d[:,0].min()>-1.65 and d[:,2].mean()>-1.05 and d[:,2].min()>-3.40
    quality=a[:,1].mean()+.05*cycle
    print(which,frac,'mean delta ordinary/source/soft',d.mean(0),'worst ordinary and soft',d[:,[0,2]].min(0),'cycle',round(cycle,3),'pass',ok,flush=True)
    if ok and (best is None or quality>best[0]):
        best=(quality,which,frac)
if best is None:best=(0.,'last',1.)
_,which,frac=best
apply(which,frac)
R.save(net,'submission/edited.pt')
print('SELECTED',which,frac,flush=True)

