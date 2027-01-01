import numpy as np, torch, cv2
import torch.nn.functional as F
import resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=180)

def flatdesc(a, limit=True):
    t=R.to_t(a)*255
    p=F.unfold(t[None],16,stride=8)[0].T.reshape(-1,3,16,16)
    sel=(p[:,0].amax((1,2))<=3)&(p[:,0].mean((1,2))<1.5)
    p=p[sel] if limit else p
    ret=[]
    for z in p.transpose(0,1):
        v=torch.arange(16,device='cuda').float()-7.5
        d=z-z.mean((1,2),keepdim=True)
        d=d-(d*v).mean((1,2),keepdim=True)/v.square().mean()*v-(d*v[:,None]).mean((1,2),keepdim=True)/v.square().mean()*v[:,None]
        q=d[:,3:-3,3:-3]
        ret.append([float(z.mean()),float(d.std())]+[float((q*d[:,3+y:13+y,3+x:13+x]).mean()/q.square().mean()) for y,x in [(0,1),(1,0),(1,1),(1,-1),(0,2),(2,0)]])
    print('flat mean,sd,corr',np.round(ret,3))
    print('red percent levels',np.round(torch.bincount(p[:,0].long().flatten()).cpu().numpy()[:5]*100/p[:,0].numel(),3))

def edges(img):
    im=R.to_t(img)[None]
    y=(im*torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]).sum(1,keepdim=True)
    # collect clean, isolated transitions with roughly uniform sides at a range of angles.
    v=torch.arange(9,device='cuda').float()-4
    x,ypos=torch.meshgrid(v,v,indexing='xy')
    out=[]
    a=F.unfold(y,9,stride=1)[0].T.reshape(-1,9,9)
    for chunk in torch.split(a,8192):
        diffx=(chunk[:,1:-1,2:]-chunk[:,1:-1,:-2])*.5
        diffy=(chunk[:,2:,1:-1]-chunk[:,:-2,1:-1])*.5
        Gx,Gy=diffx.sum((1,2)),diffy.sum((1,2))
        amp=torch.sqrt(Gx**2+Gy**2)
        ux,uy=Gx/(amp+1e-7),Gy/(amp+1e-7)
        proj=x*ux[:,None,None]+ypos*uy[:,None,None]
        # correct for locally linear ramps using flanking strips
        left=(proj<-2.2)&(proj>-4);right=(proj>2.2)&(proj<4)
        def side(mask):
            n=mask.sum((1,2))
            mu=(chunk*mask).sum((1,2))/n
            sd=(((chunk-mu[:,None,None])**2*mask).sum((1,2))/n).sqrt()
            return mu,sd
        ml,sl=side(left); mr,sr=side(right); contrast=mr-ml
        grad=diffx*ux[:,None,None]+diffy*uy[:,None,None]
        tangent=(diffy*ux[:,None,None]-diffx*uy[:,None,None])
        core=grad[:,2:5,2:5].amax((1,2))
        select=(contrast>.09)&(sl+sr<contrast*.145)&(tangent.square().mean((1,2))<.07*grad.square().mean((1,2)))&(core>contrast*.18)
        # Response difference at sub-pixel phases (fit normal CDF coefficients by probit at transition samples).
        z=(chunk-ml[:,None,None])/(contrast[:,None,None]+1e-8)
        mid=(z>.08)&(z<.92)&(proj.abs()<2.4)&select[:,None,None]
        q=torch.erfinv(2*z.clamp(.001,.999)-1)*2**.5
        n=mid.sum((1,2)).clamp_min(1);qm=(q*mid).sum((1,2))/n;dm=(proj*mid).sum((1,2))/n
        qc=q-qm[:,None,None];dc=proj-dm[:,None,None]
        slope=(qc*dc*mid).sum((1,2))/((qc**2*mid).sum((1,2))+1e-6)
        resid=(((dc-slope[:,None,None]*qc)**2*mid).sum((1,2))/n).sqrt()
        good=select&(n>=6)&(slope>.05)&(resid<.20)&((dm-slope*qm).abs()<.8)
        ang=torch.rad2deg(torch.atan2(uy,ux))%180
        out.append(torch.stack((ang[good],slope[good]),1))
    return torch.cat(out).cpu().numpy()
def report(a):
    r=[]
    for k in range(0,180,30):
        z=a[((a[:,0]-k+90)%180<105)&((a[:,0]-k+90)%180>=75),1]
        r.append([k,len(z),*np.percentile(z,[5,15,50])] if len(z) else [k,0,0,0,0])
    print(np.round(r,3))
def main():
    t=R.targets()[0];flatdesc(t); s=np.zeros((1024,1536,3),dtype='uint8');s[...,1]=75;s[...,2]=140
    flatdesc(degrade(s),False)
    print('edge target');report(edges(t))
    H=R.fit_hr(20); model=[];base=[]
    for h in H:
        h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        model.append(edges(degrade(h)));base.append(edges(R.bicubic(h)))
    print('edge simulated');report(np.concatenate(model))
    print('edge bicubic');report(np.concatenate(base))
    # noise floor, relative spectrum on training examples
    for tag,lrs in [('model',[degrade(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in H]),('bicubic',[R.bicubic(h) for h in H])]:
        d=R.profile(lrs)
        print(tag,dict((k,round(np.median(v),3)) for k,v in d.items()))
if __name__=='__main__': main()

