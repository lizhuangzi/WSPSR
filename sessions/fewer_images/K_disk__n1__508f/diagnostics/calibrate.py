import numpy as np, torch, resolve as R
import torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=3,linewidth=175,suppress=True)
# Both mean and pair frequencies matter in a clipped channel. Grouping in the
# real image mixes several unknown input values, so compare multiple levels.
def flat_metrics(p):
    p=p.astype(float)
    return [p.mean(),p.std(),(p==0).mean(),(p==2).mean(),((p[:,1:]==2)&(p[:,:-1]==2)).mean()]
a=R.targets()[0]
print("red dark field target top",np.round(flat_metrics(a[:48,:,0]),4))
for base in [0,1,2,40,100,250,255]:
    sim=degrade(np.full((1024,1536,3),base,np.uint8))[:,:,0]
    print("constant",base,np.round(flat_metrics(sim),4))
# Common displacement for red/blue relative to green on locally coherent
# achromatic detail. Phase regression across many patches limits domination
# by isolated bright stars. The patch locations check for lens dependence.
def offsets(a):
    t=R.to_t(a); n=48
    v=t.unfold(1,n,n//2).unfold(2,n,n//2)
    nr,nc=v.shape[1:3]
    v=v.reshape(3,-1,n,n)
    w=torch.hann_window(n,device='cuda')
    q=torch.fft.fft2((v-v.mean((-1,-2),keepdim=True))*w[:,None]*w[None,:])
    f=torch.fft.fftfreq(n,device='cuda')
    fy,fx=torch.meshgrid(f,f,indexing='ij');m=(fx**2+fy**2>.17**2)&(fx**2+fy**2<.44**2)
    xy=2*np.pi*torch.stack((fx[m],fy[m]),dim=1)
    res=[]
    for c in [0,2]:
        s=q[c,:,m]*q[1,:,m].conj()
        power=s.abs()
        weight=power/(power.mean(1,keepdim=True)+1e-10)
        weight=weight.clamp(max=4)
        phase=s.angle(); wn=weight/weight.sum(1,keepdim=True).clamp_min(1e-6)
        coh=(wn*phase.cos()).sum(1)
        d=torch.linalg.solve(torch.einsum('pi,ij,ik->pjk',wn,xy,xy)+.0001*torch.eye(2,device='cuda'),
                             torch.einsum('pi,pi,ij->pj',wn,phase.sin(),xy))
        sel=(coh>.7)&(power.mean(1)>power.mean(1).quantile(.35))
        if int(sel.sum())<1: res.append([np.nan]*2);continue
        res.append(d[sel].median(0).values.cpu().numpy())
    return np.array(res)
print("target offsets",offsets(a))
hrs=R.fit_hr(16)
print('generic median offsets',np.nanmedian([offsets(degrade(h[:h.shape[0]//8*8,:h.shape[1]//8*8])) for h in hrs],axis=0))
px=[R._one(a)]
stats=[[],[]]
for h in hrs:
    h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
    for k,l in enumerate([degrade(h),R.bicubic(h)]):stats[k].append(R._one(l))
for key in px[0]:
    print(key,round(px[0][key],3),*[np.array(np.quantile([z[key] for z in group],[.1,.5,.9])).round(3).tolist() for group in stats])

