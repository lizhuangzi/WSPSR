import resolve as R
import torch, numpy as np
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=150)
dev='cuda'
D=torch.cos(torch.pi*(torch.arange(8,device=dev)+.5)[None,:]*torch.arange(8,device=dev)[:,None]/8)*.5
D[0]/=2**.5
def coefs(y):
    b=y.unfold(0,8,8).unfold(1,8,8).reshape(-1,8,8)
    return D@b@D.T
def chans(im):
    r,g,b=(R.to_t(im)*255)
    y=.299*r+.587*g+.114*b
    return y-128,(b-y)*.56433,(r-y)*.71327
co=[[],[],[]]
for i,im in enumerate(R.targets()):
    yy,cb,cr=chans(im)
    ww=coefs(yy)
    for j,c in enumerate([yy,cb,cr]):
        if j: c=F.avg_pool2d(c[None,None],2)[0,0]
        co[j].append(coefs(c))
    print(i,'avgY',round(float(yy.mean()+128),1),'gray fraction',round(float((cb.abs()<.6).logical_and(cr.abs()<.6).float().mean()),3),'AC(0,1)',ww[:,0,1][ww[:,0,1].abs()>3][:21].cpu().numpy())
for j in [0,1]:
    a=torch.cat(co[j] if j==0 else co[1]+co[2])
    print('channel',j)
    for u,v in [(0,0),(0,1),(1,0),(1,1),(0,2),(2,1),(2,2),(3,3),(0,5),(5,5),(7,7)]:
        x=a[:,u,v]
        q=torch.arange(2,126,device=dev)[:,None]
        x=x[x.abs()>2.3][:15000]
        if not len(x):continue
        s=torch.cos(2*torch.pi*x[None]/q).mean(1)
        # avoid the trivial cos close to one at huge periods
        score=s*(x.abs()[None,:]>q*.65).float().mean(1).sqrt()
        best=score.topk(5).indices
        print(u,v,torch.stack([q[best,0],s[best],score[best]],1).cpu().numpy().T)

