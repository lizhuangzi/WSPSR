"""Infer sampling phase from slanted edges continued through the image boundary."""
import numpy as np,torch,torch.nn.functional as F
import resolve as R
from degrade import _make_kernel,_sample
np.set_printoptions(precision=3,suppress=True,linewidth=160)
dev='cuda'
# array is oriented with tangent first, inward normal second
def extract(ims,side):
    parts=[]
    for im in ims:
        z=R.to_t(im)
        z=z[0]*.299+z[1]*.587+z[2]*.114
        if side>=2:z=z.T
        if side%2:z=z.flip([1])
        z=z[:,:9]
        v=(z[2:,1:4]-z[:-2,1:4]).mean(1)
        peak=(v.abs()==F.max_pool1d(v.abs()[None,None],9,1,4).flatten())&(v.abs()>.027)
        idx=torch.where(peak)[0]+1
        idx=idx[(idx>=8)&(idx<z.shape[0]-8)]
        if not len(idx):continue
        patches=z[idx[:,None]+torch.arange(-8,9,device=dev)[None,:],:]*v[idx-1].sign()[:,None,None]
        low=patches.amin((1,2),keepdim=True);amp=patches.amax((1,2),keepdim=True)-low
        parts.append((patches-low)/amp.clamp_min(.04))
    return torch.cat(parts)
def curves(ims,side):
    a=extract(ims,side)
    dx,dy=(4.70,3.43) if side<2 else (3.43,4.70)
    sgn=1 if side%2==0 else -1
    # Normal is inward. Parameter pos is the absolute phase of the strong lobe.
    spots=[(.707,0.,0.,.945,sgn*.384),(.293,sgn*dx,dy,.824,sgn*.238)]
    t=torch.arange(-8,9,device=dev)[None,:,None]
    n=torch.arange(9,device=dev)[None,None,:]
    def col(v):return torch.full((len(a),1,1),float(v),device=dev,requires_grad=True)
    m,b,q,logw,lo,hi,sl,sr=[col(v) for v in [0,0,0,-.6,.05,.95,0,0]]
    def pred_in():
        p=0.
        for wt,dn,dt,sig,rho in spots:
            u=n+dn/4-3
            slope=m+2*q*u
            w=(logw.exp().square()+(sig/4)**2*(1+slope.square()-2*rho*slope)).sqrt()
            p=p+wt*(.5+.5*torch.erf((t+dt/4-b-m*u-q*u.square())/(1.41421*w)))
        return (lo+sl*(n-3))*(1-p)+(hi+sr*(n-3))*p
    with torch.enable_grad():
        opt=torch.optim.Adam([m,b,q,logw,lo,hi,sl,sr],lr=.018)
        for i in range(360):
            p=pred_in()
            diff=p[:,:,1:]-a[:,:,1:]
            reg=.04*q.square().mean()+.04*(sl.square()+sr.square()).mean()
            loss=(diff.square()+.0004).sqrt().mean()+reg
            opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                q.clamp_(-.12,.12);logw.clamp_(-2.8,1.2)
            if i==199:opt.param_groups[0]['lr']=.007
    pred=pred_in();err=(pred[:,:,1:]-a[:,:,1:]).square().mean((1,2)).sqrt()
    # Downweight lines whose continuation is poorly constrained.
    amp=(hi-lo).flatten().abs()
    err/=amp.clamp_min(.2)
    s0=(m-6*q).flatten()
    valid=(err<.105)&(amp>.4)&(s0.abs()>.22)&(s0.abs()<2.4)&(q.flatten().abs()<.085)&(logw.flatten()<.75)
    # Contrast-normalized first-column error, weighted toward reliable interior estimates.
    conf=(1/(.018+err)).clamp(max=30)*valid
    grid=np.arange(-2.5,3.51,.25)
    arr=[]
    for mode in ['reflect','replicate','none']:
        scores=[]
        for phase in grid:
            pos=phase if side%2==0 else 3-phase
            p=0.
            for wt,dn,dt,sig,rho in spots:
                # Sum along the discrete normal HR lattice; integrate along tangent.
                ns=torch.arange(-12,16,device=dev).view(1,1,-1)
                dz=(ns-pos-dn)/sig
                ww=(-.5*dz.square()).exp();ww/=ww.sum()
                loc=ns.abs() if mode=='reflect' else ns.clamp_min(0) if mode=='replicate' else ns
                u=(loc-pos)/4.-3.
                w=(logw.exp().square()+(sig/4)**2*(1-rho*rho)).sqrt()
                p0=.5+.5*torch.erf((t+(dt+rho*sig*dz)/4-b-m*u-q*u.square())/(1.41421*w))
                p=p+wt*(p0*ww).sum(2,keepdim=True)
            z=(lo-3*sl)*(1-p)+(hi-3*sr)*p
            loss=((z-a[:,:,:1]).square()+.0016).sqrt().mean((1,2))/amp.clamp_min(.2)
            scores.append(float((loss*conf).sum()/conf.sum().clamp_min(1)))
        arr.append(scores)
    return np.array(arr),int(valid.sum())
hs=R.fit_hr(30)
for title,ims in [('calibration',[_sample(im[:im.shape[0]//8*8,:im.shape[1]//8*8],_make_kernel([(.707,-.75,0,.945,.945,.384),(.293,3.95,3.43,.824,.824,.238)])) for im in hs]),('real',R.targets())]:
    rows=[];cs=[]
    for side in range(4):
        v,c=curves(ims,side);rows.append(v);cs.append(c)
    grid=np.arange(-2.5,3.51,.25)
    print(title,'counts',cs)
    for j in [0,2]:
        z=(rows[j]+rows[j+1])/2
        print('xy'[j//2],[(mode,grid[k.argmin()],round(float(k.min()),5)) for k,mode in zip(z,['reflect','replicate','none'])],'reflect vs no pad (1e-3)',np.round((z[0]-z[2])*1000,2))

