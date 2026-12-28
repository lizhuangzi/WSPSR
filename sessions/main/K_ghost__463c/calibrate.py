"""Re-estimate the submitted camera from the twenty unpaired source images.
Run in the case runner to write the fitted module to work/degrade.py.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
# Fit the relative exposure geometry.

"""Fit the expected aliased LR spectra of centered, nonnegative parametric HR kernels."""
import numpy as np, torch
import torch.nn.functional as F
import resolve as R
from pathlib import Path
import math
N=48
def spec(images, factor):
    n=N*factor
    w=torch.hann_window(n,device='cuda')
    r=torch.fft.fftfreq(n,device='cuda')*factor
    rad=(r[:,None]**2+r[None,:]**2).sqrt()
    measurements=[]
    for im in images:
        a=R.to_t(im); y=.299*a[0]+.587*a[1]+.114*a[2]
        patches=y.unfold(0,n,n//2).unfold(1,n,n//2).reshape(-1,n,n)[::2]
        p=torch.fft.fft2((patches-patches.mean((1,2),keepdim=True))*w*w[:,None]).abs().square()
        e=p[:,(rad>.07)&(rad<.16)].mean(1)
        use=(e>=torch.quantile(e,.25))&(e<=torch.quantile(e,.90))
        measurements.append((p[use]/(e[use,None,None]+1e-9)).mean(0))
    return torch.stack(measurements)
def fit():
    gt=spec(R.targets(),1)
    valid=[32,34,36,38,40,42,44,46,48,49]
    ref=spec([a for i,a in enumerate(R.fit_hr()) if i not in valid],4)
    torch.save((gt,ref),'work/powers.pt')
    g=gt.clamp_min(1e-12).log().mean(0)
    h=ref.clamp_min(1e-12).log().mean(0).exp()
    # Natural image orientation differs from scene to scene. Average the two reflected
    # generic spectra to prevent a content orientation bias from defining the camera.
    h=.5*(h+h.flip((1,)).roll(1,1))
    f=torch.fft.fftfreq(N*4,device='cuda'); x,y=f[None,:],f[:,None]
    r=torch.fft.fftfreq(N,device='cuda')
    radius=(r[:,None]**2+r[None,:]**2).sqrt()
    mask=(radius>.095)&(r.abs()[:,None]>.025)&(r.abs()[None,:]>.025)
    # torch.sinc has unstable finite precision very near zero for derivatives.
    def smooth(p):
        return F.avg_pool2d(F.pad(p[None,None],(1,1,1,1),mode='circular'),3,1)[0,0]
    rows=[]
    for form in ('normal','line','double','triple','lineplus','trail'):
        for base in ('point','linear','box','bicubic'):
            p=torch.tensor([4.0,.60,.6,-.15,0.,0.],device='cuda',requires_grad=True)
            opt=torch.optim.Adam([p],lr=.045)
            f1=f*4
            if base=='box': B=torch.cos(math.pi*f)*torch.cos(2*math.pi*f)
            elif base=='linear': B=torch.cos(math.pi*f)
            elif base=='bicubic':
                pos=torch.arange(-7.5,8,device='cuda')
                v=(pos/4).abs()
                a=torch.where(v<=1,1.5*v**3-2.5*v**2+1,torch.where(v<2,-.5*v**3+2.5*v**2-4*v+2,0))
                B=(torch.cos(2*math.pi*pos[:,None]*f)*a[:,None]).sum(0)/a.sum()
            else:B=torch.ones_like(f)
            basepow=(B[:,None]*B[None,:]).square()*h
            with torch.enable_grad():
                for step in range(210):
                    length,theta,sigma,skew,tilt,bias=p
                    z=(theta.cos()*x+theta.sin()*y)*length
                    w=.5*skew.sigmoid()
                    if form=='normal': k=(-.5*(2*math.pi*z/3.46)**2).exp().square()
                    elif form=='line': k=torch.sinc(z).square()
                    elif form=='double': k=1-4*w*(1-w)*torch.sin(math.pi*z).square()
                    elif form=='triple': k=(1-2*w+2*w*torch.cos(math.pi*z)).square()
                    elif form=='lineplus': k=(w+(1-w)*torch.sinc(z)).square()
                    else: k=1/(1+(2*math.pi*z/3.46).square())
                    power=basepow*k*((-4*math.pi**2*sigma.square())*(x.square()+y.square())).exp()
                    lr=power.reshape(4,N,4,N).sum((0,2)).clamp_min(1e-12).log()
                    resid=smooth(lr-g)+tilt*torch.log((radius+.04)/.2)+bias
                    loss=(resid[mask].square().mean()+.09*tilt.square()+.30*bias.square())
                    opt.zero_grad();loss.backward();opt.step()
                    if step==140:opt.param_groups[0]['lr']=.012
            vals=p.detach().tolist()
            rows.append((float(loss),form,base,*vals))
    for row in sorted(rows)[:18]: print("fit",row,flush=True)
    return sorted(rows)[0]

def check_color():
    for group,imgs in [('target',R.targets()),('reference',[R.bicubic(a) for a in R.fit_hr(20)])]:
        phases=[]
        for a in imgs:
            x=R.to_t(a)
            n=48; w=torch.hann_window(n,device='cuda')
            p=x.unfold(1,n,n).unfold(2,n,n).reshape(3,-1,n,n)
            z=torch.fft.fft2((p-p.mean((-2,-1),keepdim=True))*w*w[:,None])
            rel=[]
            for c in (0,2):
                cross=(z[c]*z[1].conj()).mean(0)
                rel.extend([float(torch.angle(cross[:3,5:11].sum())),float(torch.angle(cross[5:11,:3].sum()))])
            phases.append(rel)
        print(group,'channel phases',np.median(phases,0),flush=True)


check_color()
row=fit()
loss,form,base,length,angle,sigma,skew,tilt,bias=row
mix=0.5/(1+math.exp(-skew))
params=f'FORM, BASE, LENGTH, THETA, SIGMA, MIX = {form!r}, {base!r}, {length:.8f}, {angle:.8f}, {abs(sigma):.8f}, {mix:.8f}'
source = r'''import numpy as np
import torch
import torch.nn.functional as F

# Fitted values are substituted in the calibration run.
FORM, BASE, LENGTH, THETA, SIGMA, MIX = 'line', 'linear', 7.0, 0.58, 0.5, 0.25

def degrade(hr):
    """Apply the fitted spatial response to RGB, then sample at centered x4 locations."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device,torch.float32).permute(2,0,1)[None]
    # Reflect a halo before applying the convolution in Fourier space.
    pad = min(24,hr.shape[0]-1,hr.shape[1]-1)
    x = F.pad(x,(pad,pad,pad,pad),mode='reflect')
    h,w = x.shape[-2:]
    fy=torch.fft.fftfreq(h,device=device)[:,None]
    fx=torch.fft.rfftfreq(w,device=device)[None,:]
    pi=np.pi
    z=LENGTH*(np.cos(THETA)*fx+np.sin(THETA)*fy)
    if FORM=='normal':
        response=torch.exp(-.5*(2*pi*z/3.46)**2)
    elif FORM=='line':
        response=torch.sinc(z)
    elif FORM=='double':
        # Two separated exposures centered on their weighted centroid.
        response=(1-MIX)*torch.exp(2j*pi*z*MIX)+MIX*torch.exp(-2j*pi*z*(1-MIX))
    elif FORM=='triple':
        response=1-2*MIX+2*MIX*torch.cos(pi*z)
    elif FORM=='lineplus':
        response=MIX+(1-MIX)*torch.sinc(z)
    else:
        response=torch.rsqrt(1+(2*pi*z/3.46)**2)
    response=response*torch.exp(-2*pi**2*SIGMA**2*(fx.square()+fy.square()))
    for f in (fx,fy):
        if BASE=='linear':
            response=response*torch.cos(pi*f)
        elif BASE=='box':
            response=response*torch.cos(pi*f)*torch.cos(2*pi*f)
        elif BASE=='bicubic':
            pos=torch.arange(-7.5,8,device=device)
            v=(pos/4).abs()
            weights=torch.where(v<=1,1.5*v**3-2.5*v**2+1,torch.where(v<2,-.5*v**3+2.5*v**2-4*v+2,0))
            response=response*(torch.cos(2*pi*pos[:,None,None]*f)*weights[:,None,None]).sum(0)/weights.sum()
    response=response*torch.exp(3j*pi*(fx+fy))
    y=torch.fft.irfft2(torch.fft.rfft2(x)*response,s=(h,w))
    y=y[0,:,pad:pad+hr.shape[0]:4,pad:pad+hr.shape[1]:4]
    return y.round().clamp(0,255).permute(1,2,0).byte().cpu().numpy()

'''
source='\n'.join(params if l.startswith('FORM, BASE,') else l for l in source.splitlines())+'\n'
Path('work/degrade.py').write_text(source)
import sys
sys.path.insert(0,'work')

# Resolve the direction of the secondary exposure.

"""Identify the signed ghost displacement using the asymmetry of local spatial statistics."""
import sys
sys.path.insert(0,'work')
import numpy as np, torch
import torch.nn.functional as F
from pathlib import Path
import resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=170)

def asym(im):
    x=R.to_t(im);y=(x[0]*.299+x[1]*.587+x[2]*.114)[None,None]
    mean=lambda x,n:F.avg_pool2d(F.pad(x,(n//2,)*4,mode='reflect'),n,1)
    z=torch.cat([y-mean(y,3),y-mean(y,5),y.roll(-1,3)-y.roll(1,3),y.roll(-1,2)-y.roll(1,2),
                 (y.roll(1,2).roll(1,3)+y.roll(-1,2).roll(-1,3)-2*y),y.roll(-1,2).roll(-1,3)-y.roll(1,2).roll(1,3)])
    z=(z/(mean(z.square(),15)+(.7/255)**2).sqrt()).clamp(-5,5)
    z=z[:,:,8:-8,8:-8]
    # Compare large signed derivatives with derivatives at equal opposite offsets.
    vals=[]
    for dy,dx in [(0,1),(1,0),(1,1),(1,2),(2,1),(2,2),(-1,1)]:
        a=z[:,:,2:-2,2:-2].flatten(1)
        b=z[:,:,2+dy:z.shape[2]-2+dy,2+dx:z.shape[3]-2+dx].flatten(1)
        vals.append(((a*b*(a.square()-b.square())).mean(1)/(a**4).mean(1).clamp_min(1e-10)).cpu().numpy())
    return np.stack(vals)
def run():
    imgs=[a[:a.shape[0]//8*8,:a.shape[1]//8*8] for i,a in enumerate(R.fit_hr()) if i not in (32,34,36,38,40,42,44,46,48,49)]
    gt=np.stack([asym(a) for a in R.targets()])
    source=Path('work/degrade.py').read_text()
    sims=[]
    for sign in [1,-1]:
        env={};exec(source.replace('z=LENGTH*',f'z=({sign})*LENGTH*'),env)
        sim=np.stack([asym(env['degrade'](a)) for a in imgs]);sims.append(sim)
        print('sign',sign,'asymmetry',sim.mean(0),flush=True)
    print('target asymmetry',gt.mean(0),flush=True)
    mid=(sims[0].mean(0)+sims[1].mean(0))/2
    contrast=(sims[0].mean(0)-sims[1].mean(0))/2
    weight=1/(gt.var(0)+.5*(sims[0].var(0)+sims[1].var(0))+.000025)
    slopes=((gt-mid)*contrast*weight).sum((1,2))/(contrast**2*weight).sum()
    print('signed fit +1 forward -1 reverse',slopes.round(2).tolist(),np.mean(slopes),np.std(slopes)/np.sqrt(len(slopes)),flush=True)
    return 1 if np.mean(slopes)>0 else -1
chosen=run()
source=Path('work/degrade.py').read_text()
if chosen<0:
    source=source.replace('z=LENGTH*','z=-LENGTH*')
    Path('work/degrade.py').write_text(source)
print('chosen sign',chosen,flush=True)



"""Compare where the shifted exposure is formed and check stability across source images."""
import torch, numpy as np, math
import torch.nn.functional as F
N=48
def calibrate():
    targets,refs=torch.load('work/powers.pt',weights_only=True)
    f=torch.fft.fftfreq(N*4,device='cuda')
    x,y=f[None,:],f[:,None];r2=x*x+y*y
    fr=torch.fft.fftfreq(N,device='cuda')
    xlr,ylr=fr[None,:],fr[:,None]
    radius=(xlr.square()+ylr.square()).sqrt()
    mask=(radius>.095)&(xlr.abs()>.025)&(ylr.abs()>.025)
    def smooth(a):
        return F.avg_pool2d(F.pad(a[None,None],(1,1,1,1),mode='circular'),3,1)[0,0]
    h=refs.clamp_min(1e-12).log().mean(0).exp()
    h=.5*(h+h.flip((1,)).roll(1,1))
    def model(variant,ids):
        g=targets[ids].clamp_min(1e-12).log().mean(0)
        p=torch.tensor([4.5,3.3,.68,.68,-.9,0.,0.],device='cuda',requires_grad=True)
        opt=torch.optim.Adam([p],lr=.025)
        with torch.enable_grad():
            for step in range(210):
                dx,dy,s1,s2,logit,tilt,bias=p
                w=logit.sigmoid()
                a=((-2*math.pi**2*s1.square())*r2).exp()
                b=a if variant=='equal' else ((-2*math.pi**2*s2.square())*r2).exp()
                if variant=='after':
                    z=(dx*xlr+dy*ylr).repeat(4,4)/4
                else: z=dx*x+dy*y
                if variant=='after-bilinear':
                    # Linear interpolation of the displaced LR image.
                    a1,b1=dx/4,dy/4
                    ix,iy=a1.floor(),b1.floor()
                    sh=torch.exp(-2j*math.pi*(ix*xlr+iy*ylr))
                    phase=(sh*((1-a1+ix)+(a1-ix)*torch.exp(-2j*math.pi*xlr))*((1-b1+iy)+(b1-iy)*torch.exp(-2j*math.pi*ylr))).repeat(4,4)
                    power=((1-w)*a+w*b*phase).abs().square()
                else:
                    power=((1-w)*a).square()+(w*b).square()+2*w*(1-w)*a*b*torch.cos(2*math.pi*z)
                est=(h*power).reshape(4,N,4,N).sum((0,2)).clamp_min(1e-12).log()
                res=smooth(est-g)+tilt*torch.log((radius+.04)/.2)+bias
                loss=res[mask].square().mean()+.09*tilt.square()+.30*bias.square()
                opt.zero_grad();loss.backward();opt.step()
                if step==140:opt.param_groups[0]['lr']=.008
        a=p.detach().cpu().numpy();a[4]=1/(1+np.exp(-a[4]))
        return float(loss),a.round(3)
    estimates={}
    for v in ('equal','unequal','after','after-bilinear'):
        estimates[v]=model(v,slice(None))
        print('lobe settings',v,estimates[v],flush=True)
    for i in range(4):print('subset',i,model('unequal',slice(i,None,4)),flush=True)
    return estimates
estimates=calibrate()


# Resolve the direction of the secondary exposure.

"""Identify the signed ghost displacement using the asymmetry of local spatial statistics."""
import sys
sys.path.insert(0,'work')
import numpy as np, torch
import torch.nn.functional as F
from pathlib import Path
import resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=170)

def asym(im):
    x=R.to_t(im);y=(x[0]*.299+x[1]*.587+x[2]*.114)[None,None]
    mean=lambda x,n:F.avg_pool2d(F.pad(x,(n//2,)*4,mode='reflect'),n,1)
    z=torch.cat([y-mean(y,3),y-mean(y,5),y.roll(-1,3)-y.roll(1,3),y.roll(-1,2)-y.roll(1,2),
                 (y.roll(1,2).roll(1,3)+y.roll(-1,2).roll(-1,3)-2*y),y.roll(-1,2).roll(-1,3)-y.roll(1,2).roll(1,3)])
    z=(z/(mean(z.square(),15)+(.7/255)**2).sqrt()).clamp(-5,5)
    z=z[:,:,8:-8,8:-8]
    # Compare large signed derivatives with derivatives at equal opposite offsets.
    vals=[]
    for dy,dx in [(0,1),(1,0),(1,1),(1,2),(2,1),(2,2),(-1,1)]:
        a=z[:,:,2:-2,2:-2].flatten(1)
        b=z[:,:,2+dy:z.shape[2]-2+dy,2+dx:z.shape[3]-2+dx].flatten(1)
        vals.append(((a*b*(a.square()-b.square())).mean(1)/(a**4).mean(1).clamp_min(1e-10)).cpu().numpy())
    return np.stack(vals)

import math
import torch.nn.functional as F
# Relative sample coordinates; the first exposure is the stronger one.
CURRENT=(4.539,3.319,.683,.683,.286)
def render(a,params,px=1.5,py=1.5,pad='reflect'):
    dx,dy,s1,s2,w=params
    x=R.to_t(a)[None]*255
    n=9
    grid=torch.arange(-n,n+1,device='cuda')
    yy,xx=torch.meshgrid(grid,grid,indexing='ij')
    kernels=[]
    for ox,oy,s in ((px-w*dx,py-w*dy,s1),(px+(1-w)*dx,py+(1-w)*dy,s2)):
        k=(-((xx-ox).square()+(yy-oy).square())/(2*max(.38,abs(s))**2)).exp()
        kernels.append(k/k.sum())
    k=(1-w)*kernels[0]+w*kernels[1]
    out=F.conv2d(F.pad(x,(n,n,n,n),mode=pad),k.expand(3,1,-1,-1),stride=4,groups=3)
    return R.to_img(out[0]/255)

def candidates():
    gt=np.stack([asym(a) for a in R.targets()])
    ims=[a[:a.shape[0]//8*8,:a.shape[1]//8*8] for i,a in enumerate(R.fit_hr()) if i not in (32,34,36,38,40,42,44,46,48,49)]
    # Compare higher-order signed spatial statistics after a second fit with
    # independent spot widths. Include an intermediate response as a robustness check.
    pars=estimates['unequal'][1][:5].copy()
    pars[2:4]=abs(pars[2:4]).clip(.38,2.5)
    test=[np.array(CURRENT),.5*(np.array(CURRENT)+pars),pars]
    scores=[]
    for key,params in enumerate(test):
        mm=np.stack([asym(render(a,params)) for a in ims])
        scale=(gt.var(0)/len(gt)+mm.var(0)/len(mm)+.004**2)**.5
        err=np.sqrt(np.mean(((gt.mean(0)-mm.mean(0))/scale)**2))
        scores.append(err)
        print('signed moments candidate',key,params,'rms z',err,flush=True)
    pick=int(np.argmin(scores))
    if estimates['unequal'][0]>estimates['equal'][0]*.94:pick=min(pick,1)
    print('chosen lobe parameters',test[pick],flush=True)
    return test[pick]
"""Fit two cumulative Gaussian steps to isolated slanted edges, allowing for scene blur."""
import torch, math
import torch.nn.functional as F
import numpy as np,resolve as R
from pathlib import Path
def sample(images):
    pool=[]
    n=11
    g=torch.arange(n,device='cuda')-5
    gy,gx=torch.meshgrid(g,g,indexing='ij')
    for im in images:
        x=R.to_t(im)*255
        x=.299*x[0]+.587*x[1]+.114*x[2]
        a=x.unfold(0,n,4).unfold(1,n,4).reshape(-1,n,n)
        dx=(a[:,:,2:]-a[:,:,:-2])[:,1:-1]/2
        dy=(a[:,2:]-a[:,:-2])[:,:,1:-1]/2
        ax,ay=dx.mean((1,2)),dy.mean((1,2))
        theta=torch.atan2(ay,ax)
        ct,st=theta.cos()[:,None,None],theta.sin()[:,None,None]
        v=gx*ct+gy*st
        side1=v<-3;side2=v>3
        low=(a*side1).sum((1,2))/side1.sum((1,2))
        high=(a*side2).sum((1,2))/side2.sum((1,2))
        spread=(high-low).clamp_min(1)
        z=(a-low[:,None,None])/spread[:,None,None]
        sides=((z.square()*side1+(z-1).square()*side2).sum((1,2))/(side1|side2).sum((1,2))).sqrt()
        tang=((dy*ct-dx*st).square().mean((1,2))).sqrt()/spread
        sharp=(dx*ct+dy*st).amax((1,2))/spread
        ok=(spread>24)&(sides<.056)&(tang<.063)&(sharp>.24)&(sharp<.98)
        keep=ok.nonzero().flatten();keep=keep[::max(1,int(len(keep)/180))]
        if len(keep):pool.append((z[keep],theta[keep]))
    return [torch.cat(a) for a in zip(*pool)]
def fit_edges(images,sign):
    z,theta=sample(images); theta0=theta.clone()
    n=z.shape[-1];g=torch.arange(n,device='cuda')-5;gy,gx=torch.meshgrid(g,g,indexing='ij')
    a=torch.zeros(5,len(z),device='cuda',requires_grad=True)
    p=torch.tensor([1.135,.83,-.92,.17,.17],device='cuda',requires_grad=True)
    opt=torch.optim.Adam([{'params':[a],'lr':.035},{'params':[p],'lr':.005}])
    use=torch.ones(len(z),dtype=torch.bool,device='cuda')
    with torch.enable_grad():
        for step in range(320):
            angle=theta0+.28*a[0].tanh()
            cx,cy=angle.cos(),angle.sin()
            v=cx[:,None,None]*gx+cy[:,None,None]*gy-a[1,:,None,None]
            # Input offset and absolute phase are absorbed in each free edge position.
            d=(sign*(cx*p[0]+cy*p[1]))[:,None,None]
            sc=(.23*(a[2].clamp(-4,2)).exp()).square()[:,None,None]
            w=p[2].sigmoid()
            def step_fn(dist,sigma):return .5*(1+torch.erf(dist/(2*(sc+sigma.square()+.001)).sqrt()))
            q=(1-w)*step_fn(v,p[3])+w*step_fn(v-d,p[4])
            pred=a[3,:,None,None]*.08+(1+a[4,:,None,None]*.1)*q
            residual=pred-z
            error=(residual.square()+.00012).sqrt().mean((1,2))
            loss=error[use].mean()+.0002*(a[3:].square().mean())
            opt.zero_grad();loss.backward()
            if step<90:p.grad.zero_()
            opt.step()
            if step in (80,155):
                use=error.detach()<torch.quantile(error.detach(),.5)
        print('step edges',sign,'count',len(z),'median error',float(error.median()),'params dx dy mix sigmas',p[:2].tolist(),float(w),p[3:].tolist(),flush=True)
def main():
    src=Path('work/degrade.py').read_text();env={};exec(src,env)
    sign=-1 if 'z=-LENGTH*' in src else 1
    images=[a[:a.shape[0]//8*8,:a.shape[1]//8*8] for a in R.fit_hr(24)]
    fit_edges([env['degrade'](a) for a in images],sign)
    fit_edges(R.targets(),sign)
if __name__=='__main__':main()


params=candidates()
# Fit the absolute sampling origin using the physical image borders.

"""Estimate the normal sampling phase from real versus simulated border patches."""
import torch,numpy as np,resolve as R
import torch.nn.functional as F
from pathlib import Path

def covs(x):
    # Rotate each side into its own frame, with the first row at the image border.
    features=[]
    for raw in (x,x.flip((0,)),x.T,x.T.flip((0,))):
        def get(start):
            v=raw[start:start+4,4:-4].unfold(1,7,1).permute(1,0,2)
            d=v[:,1:]-v[:,:-1]
            horiz=v[:,:,1:]-v[:,:,:-1]
            norm=(d.square().mean((1,2))+horiz.square().mean((1,2))+1).sqrt().clamp_min(2)
            d=d/norm[:,None,None]; horiz=horiz/norm[:,None,None]
            sig=torch.stack([d[:,0,3],d[:,1,3],d[:,2,3],d[:,1,2],d[:,1,4],d[:,0,2],d[:,0,4],horiz[:,0,2],horiz[:,1,2],horiz[:,0,3],horiz[:,1,3]],1)
            C=sig.T@sig/len(sig)
            # Physical boundary effects are largest in covariances involving row zero.
            return C[[0,0,0,0,0,0,0,0,7,7,7,7,7,1],[0,1,2,3,4,5,7,9,7,8,9,10,1,1]]
        features.append((get(0)-(get(5)+get(10)+get(15))/3).cpu().numpy())
    return np.stack(features)
def lum(a):
    x=R.to_t(a)*255
    return .299*x[0]+.587*x[1]+.114*x[2]

def estimate():
    gt=np.stack([covs(lum(a)) for a in R.targets()])
    omit=(32,34,36,38,40,42,44,46,48,49)
    images=[lum(a[:a.shape[0]//8*8,:a.shape[1]//8*8]) for i,a in enumerate(R.fit_hr()) if i not in omit]
    dx,dy,s1,s2,mix=params
    summary={}
    g=torch.arange(-8,9,device='cuda')
    yy,xx=torch.meshgrid(g,g,indexing='ij')
    grid=np.arange(-1.,4.51,.5)
    allpred={}
    for pad in ('reflect','replicate'):
        pred=[]
        for phi in grid:
            spots=[]
            for u,v,sig in ((phi-mix*dx,phi-mix*dy,s1),(phi+(1-mix)*dx,phi+(1-mix)*dy,s2)):
                spot=(-((xx-u).square()+(yy-v).square())/(2*sig**2)).exp()
                spots.append(spot/spot.sum())
            kernel=(spots[0]*(1-mix)+spots[1]*mix)[None,None]
            results=[]
            for a in images:
                z=F.conv2d(F.pad(a[None,None],(8,8,8,8),mode=pad),kernel,stride=4)[0,0].round()
                results.append(covs(z))
            pred.append(results)
        pred=np.array(pred)
        allpred[pad]=pred
        for axis,sides in [('y',slice(0,2)),('x',slice(2,4))]:
            # Learn the direction of change with sampling phase on the generic scenes.
            # Standardize features by scene variability. Score average covariances
            # on the measured borders, with uncertainty estimated by scene bootstrap.
            v=gt[:,sides]
            t=pred[:,:,sides]
            scale=(v.var(0)/len(v)+t.var(1).mean(0)/t.shape[1]+.00008)**.5
            def choose(obs,sim):
                dist=(((obs.mean(0)-sim.mean(1))/scale)**2).mean((1,2))
                return grid[dist.argmin()],dist
            phase,dist=choose(v,t)
            rng=np.random.RandomState(37)
            picks=[choose(v[rng.randint(len(v),size=len(v))],t[:,rng.randint(t.shape[1],size=t.shape[1])])[0] for _ in range(200)]
            print('phasefit',pad,axis,'grid errors',np.round(dist,2),'estimate',phase,'10/50/90',np.percentile(picks,[10,50,90]),flush=True)
            summary[(pad,axis)]=(np.median(picks),dist.min())
            # Negative-control recovery with generic scenes split by parity.
            for j in [2,5,8]:
                print('self-test',pad,axis,grid[j],choose(t[j,0::2],t[:,1::2])[0],flush=True)
    # The borders constrain phase more strongly conditional on a boundary rule.
    # Average the two estimates when both rules fit the observations comparably.
    modes=('reflect','replicate')
    errors=np.array([sum(summary[(m,k)][1] for k in ('x','y')) for m in modes])
    weights=np.exp(-2*(errors-errors.min()))
    weights/=weights.sum()
    phases=[sum(weights[j]*summary[(m,k)][0] for j,m in enumerate(modes)) for k in ('x','y')]
    print('border mode errors,weights,phase',errors,weights,phases,flush=True)
    return phases[0],phases[1],modes[errors.argmin()]
px,py,pad=estimate()


template=r'''import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Integrate two displaced Gaussian spots per RGB channel and sample every four pixels."""
    dx, dy, sigma_main, sigma_echo, echo_weight = PARAMETERS
    center_x, center_y, boundary = ALIGNMENT
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device, torch.float32).permute(2,0,1)[None]
    radius = 9
    p = torch.arange(-radius, radius+1, device=device)
    yy, xx = torch.meshgrid(p,p,indexing='ij')
    kernel = torch.zeros_like(xx,dtype=x.dtype)
    for weight, offset, sigma in ((1-echo_weight,-echo_weight,sigma_main),
                                  (echo_weight,1-echo_weight,sigma_echo)):
        sx = center_x + offset*dx
        sy = center_y + offset*dy
        spot = torch.exp(-((xx-sx).square()+(yy-sy).square())/(2*sigma**2))
        kernel += weight * spot/spot.sum()
    # Explicit index extension also handles an 8-pixel input with a 9-pixel halo.
    for dim in (2,3):
        length = x.shape[dim]
        index = torch.arange(-radius,length+radius,device=device)
        if boundary == 'reflect':
            index = index.remainder(2*(length-1))
            index = torch.minimum(index,2*(length-1)-index)
        else:
            index = index.clamp(0,length-1)
        x = x.index_select(dim,index)
    y = F.conv2d(x,kernel.expand(3,1,-1,-1),stride=4,groups=3)
    return y[0].round().clamp(0,255).permute(1,2,0).byte().cpu().numpy()
'''
settings=tuple(float(round(v,5)) for v in params)
alignment=(float(round(px,3)),float(round(py,3)),pad)
source=template.replace('PARAMETERS',repr(settings)).replace('ALIGNMENT',repr(alignment))
Path('work/degrade.py').write_text(source)
print('final camera',settings,alignment,flush=True)
from degrade import degrade
for side in [8,16,24]:
    im=np.full((side,side,3),127,np.uint8)
    out=degrade(im)
    assert out.shape==(side//4,side//4,3) and out.dtype==np.uint8 and np.all(out==127)
R.compare(degrade,n=20)



# Test the remaining ambiguity with independent border statistics.

"""A held-out-feature check of the two boundary/phase hypotheses."""
import torch, resolve as R, numpy as np
from pathlib import Path
import torch.nn.functional as F
VALID=(32,34,36,38,40,42,44,46,48,49)

def spectrum_features(a):
    x=R.to_t(a)*255
    v=x[0]*.299+x[1]*.587+x[2]*.114
    groups=[[],[],[]]
    for flip,side in enumerate((v,v.flip((0,)),v.T,v.T.flip((0,)))):
        def one(start):
            n=32
            # Compare transverse power and complex inter-row coherence in narrow bands.
            # Local whitening prevents a single long, high-contrast edge dominating a side.
            s=side[start:start+5,4:-4].unfold(1,n,8).permute(1,0,2)
            norm=(s.diff(dim=2).square().mean((1,2))+s.diff(dim=1).square().mean((1,2))+2).sqrt()
            s=(s-s.mean(2,keepdim=True))/norm[:,None,None]
            z=torch.fft.rfft(s*torch.hann_window(n,device='cuda'))
            amp=[];phase=[];shape=[]
            for lo,hi in [(2,5),(5,8),(8,12),(12,17)]:
                zz=z[:,:,lo:hi]
                cov=torch.einsum('pri,psi->rs',zz,zz.conj())/len(s)
                power=cov.diag().real.clamp_min(.001)
                corr=cov/(power[:,None]*power).sqrt()
                amp.extend([p.log() for p in power[:3]])
                phase.extend([corr[0,1].real,corr[0,1].imag,corr[0,2].real,corr[0,2].imag,corr[1,2].real,corr[1,2].imag])
            d=s.diff(dim=2)
            for z in (d,d.diff(dim=2),s[:,1:]-s[:,:-1]):
                for k in (1,2):
                    u=z[:,0,k:-k];w=z[:,1,k:-k]
                    t=z[:,1,2*k:]
                    for other in (w,t):
                        den=(u**4+other**4).mean().clamp_min(.001)
                        shape.append((u*other*(u.square()-other.square())).mean()/den)
            return [torch.stack(z) for z in (amp,phase,shape)]
        b=one(0)
        inn=[one(k) for k in (6,12,18)]
        for j in range(3):groups[j].append((b[j]-torch.stack([r[j] for r in inn]).mean(0)).cpu().numpy())
    return [np.concatenate(g) for g in groups]

def evidence(gt,r,p):
    # Estimate the discriminant on paired generic scenes and classify other scenes.
    def project(trainids,obs):
        ra,pa=r[trainids],p[trainids]
        mid=(ra.mean(0)+pa.mean(0))/2
        delta=(ra.mean(0)-pa.mean(0))/2
        cov=(np.cov(ra.T)+np.cov(pa.T))*.5
        cov=.4*cov+.6*np.diag(cov.diagonal()+.00001)
        coef=np.linalg.solve(cov,delta)
        return (obs-mid)@coef/max(delta@coef,.000001)
    n=len(r);rtest=[];ptest=[]
    for i in range(4):
        tr=np.arange(n)%4!=i
        rtest.extend(project(tr,r[~tr]))
        ptest.extend(project(tr,p[~tr]))
    skill=(np.mean(np.array(rtest)>0)+np.mean(np.array(ptest)<0))*.5
    obs=project(np.arange(n),gt)
    rng=np.random.RandomState(112)
    boot=[project(rng.randint(n,size=n),gt[rng.randint(len(gt),size=len(gt))]).mean() for _ in range(200)]
    return float(skill),float(obs.mean()),np.percentile(boot,[10,50,90]).tolist()

def run():
    src=Path('work/degrade.py').read_text()
    old=repr(alignment)
    assert old in src
    models=[]
    for par in [(0.5,1.0,'reflect'),(-1.0,-0.5,'replicate')]:
        env={};exec(src.replace(old,repr(par)),env);models.append(env['degrade'])
    real=list(zip(*[spectrum_features(a) for a in R.targets()]))
    sims=[[],[]]
    for i,a in enumerate(R.fit_hr()):
        if i in VALID:continue
        a=a[:a.shape[0]//8*8,:a.shape[1]//8*8]
        for ix,model in enumerate(models):sims[ix].append(spectrum_features(model(a)))
    reports=[]
    for j,k in enumerate(('transverse power','inter-row phase','nonlinear shape')):
        rep=evidence(np.stack(real[j]),np.stack([u[j] for u in sims[0]]),np.stack([u[j] for u in sims[1]]))
        print('alignment discriminant',k,'CV accuracy, target coordinate, 10/50/90 (reflect +1, replicate -1)',rep,flush=True)
        reports.append(rep)
    return reports
reports=run()
reliable=[(s,c,ci) for s,c,ci in reports if s>=.75]
pos=[c for s,c,ci in reliable if ci[0]>.25 and c>.55]
neg=[c for s,c,ci in reliable if ci[-1]<-.25 and c<-.55]
direction=1 if len(pos)>=2 and not neg else -1 if len(neg)>=2 and not pos else 0


src=Path('work/degrade.py').read_text()
old=repr(alignment)
if direction:
    end=(.5,1.,'reflect') if direction>0 else (-1.,-.5,'replicate')
    new=(round(.25*alignment[0]+.75*end[0],3),round(.25*alignment[1]+.75*end[1],3),end[2])


    Path('work/degrade.py').write_text(src.replace(old,repr(new)))
    print('updated camera phase',new,flush=True)
else:
    print('insufficient evidence to distinguish the two boundary conventions; keep calibrated phase',flush=True)
import sys
sys.path.insert(0,'work')

Path('work/powers.pt').unlink(missing_ok=True)

