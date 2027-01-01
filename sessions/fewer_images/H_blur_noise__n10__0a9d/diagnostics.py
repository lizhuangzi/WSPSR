"""Reproduce the unpaired calibration and LR-risk checks used in program.md."""


def basic_profile():
    import numpy as np
    import resolve as R
    for i, a in enumerate(R.targets()):
        x = R.to_t(a)
        y = (x * x.new_tensor([.299, .587, .114])[:, None, None]).sum(0)
        dx = (y[:, 1:] - y[:, :-1]).abs()
        phase = [float(dx[:, j::8].mean() / dx.mean()) for j in range(8)]
        print("target", i, "8-pixel horizontal difference ratios", np.round(phase, 3))


def spectral_calibration():
    import resolve as R
    import numpy as np, cv2, torch
    import torch.nn.functional as F
    np.set_printoptions(precision=3,suppress=True,linewidth=160)
    imgs=R.targets()
    hr=R.fit_hr(40)
    def blocks(a):
        h,w=a.shape[:2]
        x=R.to_t(a[:h//8*8,:w//8*8])*255
        return x.unfold(1,8,8).unfold(2,8,8).reshape(-1,8,8)
    bl=torch.cat([blocks(a) for a in imgs])
    mu=bl.mean((1,2))
    k=torch.arange(8,device='cuda')[:,None]
    dct=torch.cos(k*(k.T+.5)*(torch.pi/8))*.5
    dct[0]/=2**.5
    coef=dct@bl@dct.T
    hf=coef[:,4:,4:].square().mean((1,2))
    lf=coef[:,:3,:3].square().sum((1,2))-coef[:,0,0].square()
    for low,high in [(0,5),(5,10),(10,20),(20,40),(40,70),(70,110),(110,150),(150,190),(190,220),(220,240),(240,250)]:
        sel=(mu>=low)&(mu<high)
        quiet=sel&(lf<lf[sel].quantile(.25))
        c=coef[quiet,4:,4:]
        print('noise',low,high,int(quiet.sum()),c.square().mean().sqrt().item(),(c**4).mean().item()/c.square().mean().item()**2, c.square().mean(0).sqrt().cpu().numpy().round(1).tolist() if low==110 else '')
    def spect(a):
        x=R.to_t(a)*255
        x=x.unfold(1,64,48).unfold(2,64,48).reshape(3,-1,64,64)
        win=torch.hann_window(64,device='cuda')
        ft=torch.fft.fft2((x-x.mean((-2,-1),keepdim=True))*win[None,:]*win[:,None])
        freq=torch.fft.fftfreq(64,device='cuda')
        r=(freq[:,None].square()+freq.square()).sqrt()
        cross=(ft[1].conj()*(ft[0]+ft[2])*.5).real
        v=torch.stack([cross[:,(r>=lo)&(r<lo+.05)].mean(1) for lo in np.arange(.025,.625,.05)])
        sv=v.mean(1);return (sv/sv[0]).cpu().numpy()
    def measures(arr,label):
        ss=np.stack([spect(a) for a in arr])
        print('cross',label, np.log10(np.maximum(ss,1e-8)).mean(0).round(2), 'median',np.log10(np.maximum(np.median(ss,0),1e-8)).round(2))
        pct=np.array([np.quantile(a,[.02,.1,.25,.5,.75,.9,.98]) for a in arr])
        print('percentiles',label,pct.mean(0),np.sqrt(pct.var(0)/len(pct)))
        return ss
    s=measures(imgs,'real')
    for gamma in [1,1.5]:
        for sig in [0,1.6,2.4,3.2]:
            arr=[]
            for a in hr[:32]:
                if sig: a=cv2.GaussianBlur(a,(0,0),sig)
                b=R.bicubic(a)
                arr.append(np.round(255*(b/255)**gamma).astype('uint8'))
            measures(arr,(gamma,sig))
    print('device',torch.cuda.get_device_name(0))



def channel_noise():
    import numpy as np, torch
    import resolve as R
    from degrade import degrade
    np.set_printoptions(precision=3,suppress=True)
    def inspect(images,name):
        blocks=[]
        for a in images:
            x=R.to_t(a)*255
            z=x.unfold(1,8,8).unfold(2,8,8).reshape(3,-1,8,8)
            blocks.append(z.permute(1,0,2,3))
        z=torch.cat(blocks)
        k=torch.arange(8,device='cuda')[:,None]
        dct=torch.cos(k*(k.T+.5)*(torch.pi/8))*.5
        dct[0]/=2**.5
        c=dct@z@dct.T
        mu=z.mean((2,3))
        taper=c[:,:,:3,:3].square().sum((2,3))-c[:,:,0,0].square()
        for perc in [.1,.3,.6]:
            good=((mu>24)&(mu<230)).all(1)
            structure=taper.mean(1)
            good &= structure <= structure[good].quantile(perc)
            cf=c[good]
            hf=cf[:,:,4:,4:].permute(1,0,2,3).reshape(3,-1)
            print(name,perc,'n',len(cf),'covariance',((hf@hf.T)/hf.shape[1]).cpu().numpy(),'by-channel kurtosis',((hf**4).mean(1)/hf.square().mean(1).square()).cpu().numpy())
            # Neighboring-block color residuals test for row/column-correlated noise.
            ps=cf.square().mean((0,1))
            print('DCT power h/v high-axis relative to high/high',float(ps[1:4,5:].mean()/ps[5:,5:].mean()),float(ps[5:,1:4].mean()/ps[5:,5:].mean()))
    inspect(R.targets(),'real')
    inspect([degrade(a[:a.shape[0]//8*8,:a.shape[1]//8*8]) for a in R.fit_hr(24)],'model')



def color_transitions():
    import cv2, numpy as np, torch
    import torch.nn.functional as F
    import resolve as R
    np.set_printoptions(precision=3,suppress=True,linewidth=180)
    rng=np.random.default_rng(123)
    def edge(a):
        result=[]
        for x in [R.to_t(a)*255,R.to_t(a).transpose(1,2)*255]:
            # Endpoints and interior of long, nearly isolated transitions.
            patches=x.unfold(2,13,2).permute(1,2,3,0).reshape(-1,13,3)
            l,r=patches[:,:4].mean(1),patches[:,-4:].mean(1)
            d=r-l
            length=d.norm(dim=1)
            spread=(patches[:,:4]-l[:,None]).square().mean((1,2))+(patches[:,-4:]-r[:,None]).square().mean((1,2))
            sel=(length>60)&(spread<240)
            l,r,d,mid=l[sel],r[sel],d[sel],patches[sel,6]
            t=((mid-l)*d).sum(1,keepdim=True)/d.square().sum(1,keepdim=True)
            lin=l+t*d
            # Tangent of predicted RGB mixture w.r.t. an output power at exponent one.
            def xlogx(v): return v*v.clamp_min(.01).log()
            deriv=xlogx(lin)-((1-t)*xlogx(l)+t*xlogx(r))
            deriv-=d*(deriv*d).sum(1,keepdim=True)/d.square().sum(1,keepdim=True)
            use=(t[:,0]>.15)&(t[:,0]<.85)&(deriv.norm(dim=1)>3)
            w=deriv[use]
            result.append([float((w*(mid-lin)[use]).sum()),float(w.square().sum()),int(use.sum())])
        return np.sum(result,0)
    targets=R.targets()
    refs=R.fit_hr(40)
    def stats(name,arr):
        e=np.stack([edge(a) for a in arr])
        print(name,'edge fit',e[:,0].sum()/e[:,1].sum(),'n',int(e[:,2].sum()),'per image',np.round(e[:,0]/np.maximum(e[:,1],1),2))
        # Look for plateaus at white/black that could constrain exposure or offsets.
        for a in arr[:10] if name=='target' else []:
            b=cv2.blur(a.astype('float32'),(9,9))
            print('ends', np.quantile(b.reshape(-1,3),[.0001,.9999],axis=0).round(1).tolist())
    stats('target',targets)
    b=[R.bicubic(cv2.GaussianBlur(a,(0,0),1.5)) for a in refs]
    for gamma in [1,1.25,1.5,1.8]:
        arr=[np.rint(255*(a.astype('float32')/255)**gamma+rng.normal(0,7,a.shape)).clip(0,255).astype('uint8') for a in b]
        stats(gamma,arr)
    # Detect cross-image noise reuse.
    hs=np.stack([(a.astype('float32')-cv2.GaussianBlur(a.astype('float32'),(0,0),.7))[:250,:500].ravel() for a in targets])
    print('cross-image residual correlation', np.round(np.corrcoef(hs),3))



def edge_profiles():
    import cv2, numpy as np, torch
    import torch.nn.functional as F
    import resolve as R
    np.set_printoptions(precision=3,suppress=True)
    def features(a):
        x=R.to_t(a)*255
        output=[]
        for z in [x,x.transpose(1,2)]:
            # Three neighboring scan lines reduce noise. Use only near-vertical edges in this view.
            z=F.avg_pool2d(z[None],(3,1),1)[0]
            line=z[:,::2].unfold(-1,19,2).reshape(-1,19)
            left,right=line[:,:4].mean(1),line[:,-4:].mean(1)
            valid=((left-right).abs()>55)&(line[:,:4].std(1)<7)&(line[:,-4:].std(1)<7)
            line,left,right=line[valid],left[valid],right[valid]
            desc=right<left
            line[desc]=line[desc].flip((1,))
            lo,hi=torch.minimum(left,right),torch.maximum(left,right)
            n=(line-lo[:,None])/(hi-lo)[:,None]
            n=F.conv1d(n[:,None],n.new_tensor([.2,.6,.2])[None,None])[...,0:].squeeze(1)
            valid=((n[:,1:]-n[:,:-1]).amin(1)>-.22)&(n[:,5]<.25)&(n[:,11]>.75)
            n,lo,hi=n[valid],lo[valid],hi[valid]
            def crossing(t):
                j=(n>=t).int().argmax(1).clamp(1,n.shape[1]-1)
                i=torch.arange(len(j),device='cuda')
                return j-1+(t-n[i,j-1])/(n[i,j]-n[i,j-1]).clamp_min(.001)
            p,q,r=[crossing(t) for t in [.18,.5,.82]]
            width=r-p
            skew=(r+p-2*q)/width.clamp_min(.01)
            output.append(torch.stack([skew,width,lo,hi],1))
        vals=torch.cat(output)
        rows=[]
        for mask in [(vals[:,2]<25)&(vals[:,3]>90), (vals[:,2]>35)&(vals[:,3]>120), (vals[:,3]-vals[:,2]>90)]:
            v=vals[mask]
            rows.append([float(v[:,0].mean()),float(v[:,1].median()),len(v)])
        return rows
    def report(tag,images):
        vals=np.array([features(a) for a in images])
        print(tag,'image median',np.nanmedian(vals,0),'weighted',np.nansum(vals[:,:,:2]*vals[:,:,2:],0)/vals[:,:,2:].sum(0),'perimage strong skew',vals[:,2,0].round(3))
    real=R.targets();report('target',real)
    hr=R.fit_hr(40)
    b=[R.bicubic(cv2.GaussianBlur(a,(0,0),1.5)) for a in hr]
    rng=np.random.default_rng(13)
    for gamma in [.8,1,1.3,1.6]:
        report(gamma,[np.rint(255*(a.astype('float32')/255)**gamma+rng.normal(0,7,a.shape)).clip(0,255).astype('uint8') for a in b])



def tone_calibration():
    """Estimate a possible common tone power with calibration on unpaired natural scenes."""
    import numpy as np, cv2, torch
    import torch.nn.functional as F
    import resolve as R
    from degrade import degrade
    np.set_printoptions(precision=3,linewidth=140,suppress=True)

    def features(a):
        x=R.to_t(a)[None]
        def blur(z,s):
            n=int(3*s)
            v=torch.arange(-n,n+1,device='cuda')/s
            k=(-v.square()/2).exp();k=k/k.sum()
            k2=(k*k[:,None]).expand(z.shape[1],1,-1,-1)
            return F.conv2d(F.pad(z,(n,n,n,n),'reflect'),k2,groups=z.shape[1])
        raw = x
        x=blur(x,1.25)[:,:,::2,::2]
        lum=x.mean(1,keepdim=True)
        out={}
        def add(name,vals):
            out[name]=torch.cat([v.flatten() for v in vals]).cpu().numpy()
        qt=lambda z,p: torch.quantile(z.flatten(),z.new_tensor(p))
        add('hist',[qt(lum,[.01,.05,.15,.3,.5,.7,.85,.95,.99]), qt(x,[.1,.5,.9])])
        # Shape of the shadow and highlight shoulders, including clipping after noise.
        t8=raw*255
        cuts=[0,3,7,14,28,50]
        tails=[]
        for chan in (t8,255-t8):
            c=torch.stack([(chan<=t+.01).float().mean() for t in cuts])
            vals=(c+2e-4).log()
            tails.extend([vals[1:]-vals[:-1],vals[-1:]])
        add('tails',tails)
        colmax=x.max(1).values;colmin=x.min(1).values
        sat=(colmax-colmin)/(colmax+.01)
        sat=sat[:,None]
        masks=list(torch.tensor_split(torch.argsort(lum.flatten()),4))
        add('chroma',[qt(sat.flatten()[m],[.2,.5,.8]) for m in masks])
        for sig in [1.4,4.5]:
            b=blur(x,sig)
            dy=x-b
            y=b.mean(1,keepdim=True)
            yd=dy.mean(1,keepdim=True)
            masks=list(torch.tensor_split(torch.argsort(y.flatten()),4))
            def detail(idx):
                d=yd.flatten()[idx]
                return torch.cat((qt(d.abs(),[.5,.85,.95]).clamp_min(.0001).log(),
                                 (qt(d,[.05,.95])/(qt(d.abs(),[.9])+.001))))
            add('detail'+str(sig),[detail(m) for m in masks])
            # Contrast across channels at the same edge: strong shared scene shading,
            # summarized within a pixel to reduce dependence on scene texture.
            hi=b.argmax(1,keepdim=True);lo=b.argmin(1,keepdim=True)
            d1=dy.gather(1,hi);d2=dy.gather(1,lo)
            good=((d1*d2)>0)&(yd.abs()>.012)&(sat>.18)
            rat=(d1.abs()+.005).log()-(d2.abs()+.005).log()
            cr=(b.max(1,keepdim=True).values+.01).log()-(b.min(1,keepdim=True).values+.01).log()
            add('colorgrad'+str(sig),[qt(rat[good]/cr[good].clamp_min(.12),[.15,.4,.6,.85])])
        return out

    def calibration():
        rng=np.random.default_rng(123)
        hrs=R.fit_hr(40)
        base=[R.bicubic(cv2.GaussianBlur(h,(0,0),1.5)) for h in hrs]
        powers=np.array([.8,1,1.25,1.55])
        rows=[]
        for gamma in powers:
            rows.append([features(np.rint(255*(im.astype(np.float32)/255)**gamma+rng.normal(0,7,im.shape)).clip(0,255).astype('uint8')) for im in base])
        targets=[features(a) for a in R.targets()]
        keys=list(targets[0])
        for groups in [[k] for k in keys]+[['hist','chroma'],keys[2:],keys]:
            def cat(d):return np.concatenate([d[k] for k in groups])
            data=np.array([[cat(d) for d in rows_g] for rows_g in rows])
            case=np.array([cat(d) for d in targets])
            # Fisher projection using within-scene response to log gamma and
            # shrinkage covariance of natural between-scene differences.
            def model(ids):
                d=data[:,ids]
                slope=np.sum(np.log(powers/powers[1])[:,None,None]*(d-d[1:2]),axis=(0,1))/(len(ids)*np.log(powers/powers[1]).dot(np.log(powers/powers[1])))
                center=d[1].mean(0)
                sd=d[1].std(0).clip(1e-4)
                cov=np.cov(((d[1]-center)/sd).T)
                cov=.70*cov+.30*np.eye(len(sd))
                coef=np.linalg.solve(cov,slope/sd)/sd
                coef/=np.dot(coef,slope)
                return lambda a:(a-center)@coef
            # Estimate detection uncertainty on images left entirely out of calibration.
            pred=np.zeros(data.shape[:2])
            for i in range(5):
                train=np.flatnonzero(np.arange(40)%5!=i)
                test=np.flatnonzero(np.arange(40)%5==i)
                pred[:,test]=model(train)(data[:,test])
            guess=model(np.arange(40))(case)
            print(groups,'actual predictions by power',np.exp(pred.mean(1)).round(2),
                  'LOO single-img log-sd',np.round(pred.std(1),2),'target geom',np.exp(guess.mean()).round(3),
                  'per image',np.exp(guess).round(2),'mean se log',round(guess.std()/np.sqrt(10),3),flush=True)
    calibration()




def direction_and_profile():
    import numpy as np, torch, cv2
    import torch.nn.functional as F
    import resolve as R
    from degrade import degrade
    np.set_printoptions(precision=3,linewidth=160,suppress=True)

    def measure(a):
        x=R.to_t(a)*255
        tiles=x.unfold(1,64,48).unfold(2,64,48).reshape(3,-1,64,64)
        w=torch.hann_window(64,device=x.device)
        ft=torch.fft.fft2((tiles-tiles.mean((-1,-2),keepdim=True))*w*w[:,None])
        f=torch.fft.fftfreq(64,device=x.device)
        fy,fx=torch.meshgrid(f,f,indexing='ij')
        rad=(fx.square()+fy.square()).sqrt()
        ang=torch.atan2(fy,fx)
        spectrum=ft[1].conj()*ft[[0,2]]
        s=spectrum.mean(1)
        shifts=[]
        for pair in s:
            k=(rad>.07)&(rad<.33)
            # Fit phase slope, allowing for sign cancellation in weak bins.
            xy=torch.stack([fx[k],fy[k]],dim=1)*2*torch.pi
            weights=pair[k].abs()*(rad[k]**2)
            sol=torch.linalg.lstsq(xy*weights.sqrt()[:,None],pair[k].angle()*weights.sqrt()).solution
            shifts.extend(sol.cpu().tolist())
        stats=[]
        for angle in np.arange(4)*np.pi/4:
            mask=(ang-angle).sin().abs()<np.sin(np.pi/8)
            v=[float(s.real.mean(0)[mask&(rad>=lo)&(rad<hi)].mean()) for lo,hi in [(.076,.16),(.17,.24),(.27,.34),(.375,.45)]]
            stats.append(np.log10(np.maximum(v,1e-8)/v[0]))
        return shifts,np.array(stats)
    def report(name,ims):
        z=[measure(a) for a in ims]
        print(name,'rg/bg phase slope per image',np.array([p[0] for p in z]).round(3) if name=='real' else np.median([p[0] for p in z],0))
        values=np.stack([p[1] for p in z])
        print('angular x band means', values.mean(0),'std',values.std(0))
        # Remove image-wide radial power to summarize shape with angle.
        anis=values-values.mean(1,keepdims=True)
        print('last-band angle effect',anis[:,:,-1].mean(0),'se',anis[:,:,-1].std(0)/len(ims)**.5)
    real=R.targets()
    report('real',real)
    hr=[a[:a.shape[0]//8*8,:a.shape[1]//8*8] for a in R.fit_hr(40)]
    report('model',[degrade(a) for a in hr])
    R.compare(degrade,n=32)


def sampling_alignment():
    """Calibrate the decimation phase using statistics on the first LR interval."""
    import cv2,numpy as np,torch
    import torch.nn.functional as F
    import resolve as R
    np.set_printoptions(suppress=True,precision=3,linewidth=160)
    def stats(a):
        x=R.to_t(a)[None]*255
        results=[]
        for z in [x,x.flip((3,)),x.transpose(2,3),x.transpose(2,3).flip((3,))]:
            rows=[]
            # Normalize by nearby structure along the same short strip to reduce scene variation.
            for length in [1,5]:
                b=F.avg_pool2d(z[:,:,:,:14],(length,1),1)[0]
                lum=(b*b.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
                d=lum[:,1:]-lum[:,:-1]
                scale=(d[:,:9].square().mean(1)+(5/length**.5)**2).sqrt()
                dn=(d/scale[:,None]).clamp(-4,4)
                # Compare first interval to interior intervals for local slope, power, covariance.
                for p in [1,2]:
                    power=dn.abs().pow(p)
                    rows.append(float((power[:,0]-power[:,2:7].mean(1)).mean()))
                rows.append(float((dn[:,0]*dn[:,1]-(dn[:,2:6]*dn[:,3:7]).mean(1)).mean()))
                bx=b[:,:,1:]-b[:,:,:-1]
                cross=bx[1]*(bx[0]+bx[2])/(2*scale[:,None].square())
                rows.append(float((cross[:,0]-cross[:,2:7].mean(1)).clamp(-7,7).mean()))
                rows.append(float((dn[:,0]-dn[:,2:7].mean(1)).mean()))
                # Strong structures; estimate shrinkage of first edge after removing noise.
                pick=scale>12
                rows.append(float(dn[pick,0].abs().mean()-dn[pick,2:7].abs().mean()) if pick.any() else 0.)
            results.append(rows)
        return np.array(results)
    def render(a,offset,border,rng):
        # Shift the sampling grid with the same composite PSF used in the model.
        i=np.arange(-16,17)
        u=np.abs((i-offset)/4)
        cubic=np.where(u<=1,1.5*u**3-2.5*u**2+1,np.where(u<2,-.5*u**3+2.5*u**2-4*u+2,0))
        g=np.convolve(cubic/cubic.sum(),cv2.getGaussianKernel(13,1.5).ravel())
        f=cv2.sepFilter2D(a,cv2.CV_32F,g,g,borderType=border)[::4,::4]
        return np.clip(np.rint(f+rng.normal(0,7,f.shape)),0,255).astype(np.uint8)
    def main():
        rng=np.random.default_rng(101)
        t=np.stack([stats(a) for a in R.targets()])
        hr=[a[:a.shape[0]//8*8,:a.shape[1]//8*8] for a in R.fit_hr(40)]
        # Include azimuths and scene structures naturally present in the reference data.
        for border in [cv2.BORDER_REFLECT,cv2.BORDER_REPLICATE,cv2.BORDER_REFLECT_101]:
            grid=np.array([0.,1.5,3.])
            d=np.stack([np.stack([stats(render(a,off,border,rng)) for a in hr]) for off in grid])
            for g in [0,1,2,3]:
                # Left vs right and top vs bottom separately. Compare magnitude collapse
                # on each side because edge content shifts between sky and ground.
                center=d[1,:,g].mean(0)
                sd=d[1,:,g].std(0).clip(.015)
                cov=.6*np.cov(((d[1,:,g]-center)/sd).T)+.4*np.eye(len(sd))
                slope=(d[2,:,g].mean(0)-d[0,:,g].mean(0))/3
                coef=np.linalg.solve(cov,slope/sd)/sd
                coef/=np.dot(coef,slope)
                v=1.5+(t[:,g]-center)@coef
                print('pad',border,'side',g,'target estimate',round(v.mean(),2),'se',round(v.std()/len(v)**.5,2),'synthetics',
                      np.round(1.5+(d[:,:,g].mean(1)-center)@coef,2), 'image sd',round(np.std((d[1,:,g]-center)@coef),2),
                      'target features',t[:,g].mean(0).round(2),'center',center.round(2))
            asym=d[:,:,0]-d[:,:,1]
            tc=t[:,0]-t[:,1]
            center=asym[1].mean(0)
            sd=asym[1].std(0).clip(.02)
            slope=(asym[2].mean(0)-asym[0].mean(0))/3
            w=slope/sd**2;w/=w.dot(slope)
            print('paired horizontal phase by image', (1.5+(tc-center)@w).round(2))
    main()




def real_noise_risk():
    """Gaussian-noise risk estimate for the clean LR prediction on actual source data."""
    import numpy as np, torch, cv2, resolve as R
    import torch.nn.functional as F
    from degrade import degrade

    np.set_printoptions(precision=3,linewidth=160)
    model=R.load()
    model.load_state_dict(torch.load("submission/edited.pt",map_location="cpu",weights_only=True))
    base=R.load()
    torch.manual_seed(337)
    def project(z,sigma):
        u=np.abs((np.arange(16)-7.5)/4)
        r=np.where(u<1,1.5*u**3-2.5*u**2+1,-.5*u**3+2.5*u**2-4*u+2)
        g=np.convolve(r/r.sum(),cv2.getGaussianKernel(13,sigma).ravel())
        k=z.new_tensor(g)
        horizontal=k.view(1,1,1,-1).expand(3,1,1,-1)
        vertical=k.view(1,1,-1,1).expand(3,1,-1,1)
        z=F.conv2d(F.pad(z.clamp(0,1),(12,15,0,0),'reflect'),horizontal,stride=(1,4),groups=3)
        return 255*F.conv2d(F.pad(z,(0,0,12,15),'reflect'),vertical,stride=(4,1),groups=3).clamp(0,1)

    def measure(ims,name,hr=None):
        rows=[]
        for i,a in enumerate(ims):
            crop=128; h,w=a.shape[:2]
            vals=[]
            for fy,fx in [(.5,.5),(.2,.7),(.75,.3)]:
                top,left=round((h-crop)*fy),round((w-crop)*fx)
                x=R.to_t(a[top:top+crop,left:left+crop])[None]
                z=(torch.randint_like(x,0,2)*2-1)
                # Eligibility uses neighbors only, excluding the observed pixel itself.
                mu=(F.avg_pool2d(x,7,1,3)*49-x)/48
                good=(mu>.12)&(mu<.88)
                good[:,:,:6]=False;good[:,:,-6:]=False;good[:,:,:,:6]=False;good[:,:,:,-6:]=False
                if good.sum()<100: continue
                images=torch.cat([x,x+.75/255*z,x-.75/255*z])
                for_model=[]
                for net in (base,model):
                    sr=net(images)
                    for sig in [.9,1.2,1.5,1.8,2.1]:
                        clean=project(sr,sig)
                        residual=clean[0:1]-255*x
                        div=((clean[1:2]-clean[2:3])/1.5*z)[good].mean()
                        mse=residual[good].square().mean()
                        risk=mse+98*div-49
                        strength=49*(1-div)/mse
                        row=[float(risk),float(strength),float(div)]
                        if hr is not None:
                            gt=R.to_t(hr[i][4*top:4*(top+crop),4*left:4*(left+crop)])[None]
                            row.append(float((clean[0:1]-project(gt,1.5))[good].square().mean()))
                        for_model.append(row)
                vals.append(for_model)
            if vals: rows.append(np.mean(vals,0))
        arr=np.stack(rows).reshape(len(rows),2,5,-1)
        print(name,'mean by net and projected sigma; SURE MSE, optimum residual multiplier, divergence, optional true MSE',arr.mean(0).round(2))
        print(name,'model SURE per image',arr[:,1,:,0].round(1),flush=True)
    measure(R.targets(),'real')
    hrs=R.fit_hr()[40:]
    hrs=[np.ascontiguousarray(a[:a.shape[0]//8*8,:a.shape[1]//8*8]) for a in hrs]
    measure([degrade(h) for h in hrs],'held out',hrs)



if __name__ == "__main__":
    basic_profile()
    spectral_calibration()
    channel_noise()
    color_transitions()
    edge_profiles()
    tone_calibration()
    direction_and_profile()
    sampling_alignment()
    real_noise_risk()

