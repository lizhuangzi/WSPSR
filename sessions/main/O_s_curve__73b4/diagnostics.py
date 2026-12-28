import numpy as np
import cv2
import torch
import torch.nn.functional as F
import resolve as R

def profile_sources():
    import numpy as np, torch, cv2
    import resolve as R
    T=R.targets()
    H=R.fit_hr(40)
    B=[R.bicubic(h) for h in H[:20]]
    print('GPU',torch.cuda.get_device_name(), 'shapes', [t.shape for t in T], 'generic', [h.shape for h in H], flush=True)
    p,b=R.profile(T),R.profile(B)
    for k,a in p.items():
        print(k,'target, bicubic, z', np.round([a.mean(), b[k].mean(), (a.mean()-b[k].mean())/(a.var(ddof=1)/20+b[k].var(ddof=1)/20+1e-12)**.5],3))
    for name,imgs in [('target',T),('generic',B)]:
        hist=np.array([[np.bincount(a[...,i].ravel(),minlength=256) for i in range(3)] for a in imgs])
        print(name,'minmax per channel',[(np.where(v)[0][[0,-1]]).tolist() for v in hist.sum(0)])
        print(name,'rare levels',np.where((hist.sum((0,1)) < 5))[0], 'common endpoints', np.round(hist.sum((0,1))[[0,1,2,3,4,8,16,235,250,251,252,253,254,255]]/hist.sum(),5))
        st=[]
        for a in imgs:
            x=R.to_t(a)*255
            dx=(x[:,:,1:]-x[:,:,:-1]).abs()
            st.append([float(dx[:,:,i::8].mean()) for i in range(8)])
        st=np.array(st)
        print(name,'d8', (st/st.mean(1,keepdims=True)).mean(0))
    print('target profiles per image',np.round(np.stack([p[k] for k in ['lum_spectrum_6','fine_noise','phase2_red','phase2_green','phase2_blue','value_low','value_high','chroma_high_vs_lum']]).T,2))



def histograms_and_edges():
    import numpy as np, torch
    import torch.nn.functional as F
    import resolve as R
    np.set_printoptions(suppress=True,linewidth=170,precision=2)
    def inspect(imgs,group):
        hist=np.stack([np.bincount(a.flatten(),minlength=256) for a in imgs])
        rates=hist/np.sum(hist,axis=1,keepdims=True)
        print(group,'percent per bin',rates.mean(0).reshape(16,16)*100)
        print('quantiles', np.percentile(np.stack([np.percentile(a,[.1,1,5,10,25,50,75,90,95,99,99.9]) for a in imgs]),[25,50,75],axis=0))
        print('per img mean',np.round([a.mean((0,1)) for a in imgs]))
        print('missing levels', [np.where(v==0)[0].tolist()[:45] for v in hist[:4]])
        fv=[]; hpv=[]; ec=[]; cc=[]
        for a in imgs:
            X=R.to_t(a)[None]*255
            y=X.mean(1,keepdims=True)
            # highpass 2nd order separable difference at multiple flatness/intensity bands
            k=torch.tensor([1.,-2.,1.],device='cuda')
            res=F.conv2d(X,(k[:,None]*k).expand(3,1,3,3),groups=3)/6
            g=(F.max_pool2d(y,7,stride=1,padding=3)+F.max_pool2d(-y,7,stride=1,padding=3))[...,1:-1,1:-1]
            m=y[...,1:-1,1:-1]
            row=[]
            for lo,hi in [(5,25),(25,90),(90,170),(170,247)]:
                mask=(m>lo)&(m<hi)
                if mask.sum()<100: row.append([np.nan]*3);continue
                q=torch.quantile(g[mask],.15)
                sel=(mask&(g<=q)).expand_as(res)
                row.append([float(q),float(res[sel].square().mean().sqrt()),float(res[sel].abs().mean())])
            fv.append(row)
            # bright narrow-transition edges: normalise neighbouring gradients by middle gradient
            rows=[]
            for x in (X,X.transpose(2,3)):
                d=torch.diff(x,dim=3)
                patches=d.unfold(3,9,1)
                peak=patches[...,4]
                sel=(peak.abs()>30)&(peak.abs()>=patches.abs().amax(-1))&(x[:,:,:,4:-5]>5)&(x[:,:,:,5:-4]<250)
                if sel.any():
                    pp=patches[sel]; rows.append((pp/pp[:,4:5]).median(0).values.cpu().numpy())
            ec.extend(rows)
        print('flat range/res rms/mae',np.nanmedian(fv,0))
        print('edge gradient profile',np.median(ec,axis=0))
    T=R.targets();B=[R.bicubic(a) for a in R.fit_hr(35)]
    inspect(T,'target');inspect(B,'bicubic')



def compare_edges():
    import numpy as np
    import torch
    import torch.nn.functional as F
    import cv2
    import resolve as R
    np.set_printoptions(precision=3,suppress=True,linewidth=150)


    def stats(imgs):
        allrows=[]
        for img in imgs:
            # Extract isolated transitions between locally constant plateaus.
            x=R.to_t(img)*255
            rows=[]
            for z in (x,x.transpose(1,2)):
                if z.shape[-1]<12: continue
                v=z.unfold(2,12,1)
                l=v[...,:3];r=v[...,-3:]
                step=r.mean(-1)-l.mean(-1)
                mask=(step.abs()>45)&(torch.diff(l,dim=-1).abs().amax(-1)<3)&(torch.diff(r,dim=-1).abs().amax(-1)<3)
                v=v[mask]
                if not len(v):continue
                v=torch.where((v[:,0]>v[:,-1])[:,None],v.flip(-1),v)
                a,b=v[:,:3].mean(-1),v[:,-3:].mean(-1)
                v=(v-a[:,None])/(b-a)[:,None]
                # Central edge, with no major reversals. Interpolated crossing positions.
                v=v[(v[:,4]<.38)&(v[:,7]>.62)&(torch.diff(v,dim=1).amin(1)>-.10)]
                if len(v)==0:continue
                crosses=[]
                for q in [.08,.2,.35,.5,.65,.8,.92]:
                    i=(v<q).int().sum(1).clamp(1,11)
                    k=torch.arange(len(v),device=v.device)
                    crosses.append(i-1+(q-v[k,i-1])/(v[k,i]-v[k,i-1]).clamp_min(.005))
                c=torch.stack(crosses,1)
                rows.append(torch.stack([c[:,5]-c[:,1],c[:,6]-c[:,0],c[:,3]-c[:,1],c[:,5]-c[:,3],v[:,2:5].amin(1),v[:,7:10].amax(1)],1))
            if rows:
                p=torch.cat(rows)
                if len(p)>20:
                    allrows.append(torch.quantile(p,torch.tensor([.1,.5,.9],device=p.device),dim=0).cpu().numpy())
        return np.median(allrows,0)
    def sample(h,method,param):
        if method=='post':
            a=R.bicubic(h)
            return cv2.GaussianBlur(a,(5,5),param)
        if method=='pre':
            a=cv2.GaussianBlur(h,(0,0),param)
            return R.bicubic(a)
        if method=='point':
            a=cv2.GaussianBlur(h,(0,0),param)
            return cv2.resize(a,None,fx=.25,fy=.25,interpolation=cv2.INTER_LINEAR)
        return R.bicubic(h)
    H=R.fit_hr(20)
    T=R.targets()
    print('target edges',stats(T),flush=True)
    for method,param in [('base',0),('post',.55),('post',.65),('pre',1.8),('pre',2.2),('point',2.6),('point',3.0)]:
        a=[sample(h,method,param) for h in H]
        p=R.profile(a)
        print(method,param,'edge',stats(a),'spectra',[round(p['lum_spectrum_'+str(i)].mean(),3) for i in range(1,7)],flush=True)



def tile_spectra():
    import numpy as np, torch, cv2
    import torch.nn.functional as F
    import resolve as R
    np.set_printoptions(precision=2,suppress=True,linewidth=160)
    def tiles(imgs):
        data=[]
        for a in imgs:
            x=R.to_t(a)*255
            y=.299*x[0]+.587*x[1]+.114*x[2]
            p=y.unfold(0,48,32).unfold(1,48,32).contiguous().reshape(-1,48,48)
            m=p.mean((1,2))
            win=torch.hann_window(48,device='cuda')
            ps=(torch.fft.fft2((p-m[:,None,None])*win[:,None]*win[None,:]).abs().square())
            f=torch.fft.fftfreq(48,device='cuda')
            rad=(f[:,None]**2+f[None,:]**2).sqrt()
            def band(r,s):
                return ps[:,(rad>=r)&(rad<s)].mean(1).log10()
            bs=[band(*r) for r in [(.07,.15),(.20,.27),(.33,.40),(.43,.5),(.52,.59),(.61,.70)]]
            h,w=a.shape[:2]
            coords=torch.meshgrid(torch.arange((h-48)//32+1,device='cuda'),torch.arange((w-48)//32+1,device='cuda'),indexing='ij')
            pos=sum(((g.flatten()*32+24)/d*2-1)**2 for g,d in zip(coords,(h,w)))
            data.append(torch.stack([m,p.std((1,2)),pos,*bs],1).cpu().numpy())
        d=np.concatenate(data)
        for lo,hi in [(0,40),(40,100),(100,170),(170,256)]:
            s=d[(d[:,0]>=lo)&(d[:,0]<hi)&(d[:,1]>6)&(d[:,1]<65)]
            print(lo,len(s), 'band ratios', np.median(np.diff(s[:,3:],axis=1),axis=0),'ratio quantiles',np.quantile(s[:,-2]-s[:,5],[.1,.5,.9]))
        for reg in [0,1]:
            s=d[(d[:,2]>.75)==reg]; s=s[(s[:,1]>10)&(s[:,1]<65)]
            print('outer',reg,np.median(np.diff(s[:,3:],axis=1),0))
    T=R.targets();H=R.fit_hr(32)
    print('target');tiles(T)
    base=[R.bicubic(a) for a in H]
    for s in [0,.5,.55,.6]:
        print('gauss',s)
        tiles([cv2.GaussianBlur(a,(5,5),s) if s else a for a in base])



def measure_channel_shifts():
    import numpy as np, torch
    import resolve as R
    def shifts(a):
        x=R.to_t(a); h,w=x.shape[1:]
        win=torch.hann_window(96,device='cuda')
        f=torch.fft.fftfreq(96,device='cuda')
        fy,fx=torch.meshgrid(f,f,indexing='ij')
        coords=torch.stack([fy,fx],-1)
        sel=(fx.square()+fy.square()>.12**2)&(fx.square()+fy.square()<.38**2)
        mat=coords[sel]*(-2*np.pi)
        p=x.unfold(1,96,80).unfold(2,96,80)
        Z=torch.fft.fft2((p-p.mean((-1,-2),keepdim=True))*win[:,None]*win)
        ans=[]
        for j in [0,2]:
            cross=(Z[j]*Z[1].conj())[...,sel]
            phase=cross.angle()
            # Weight high SNR coefficients softly and downweight unrelated colours.
            weight=cross.abs().sqrt()/(1+(phase/.7).square())
            A=mat.T@(weight[...,None]*mat)
            B=(weight*phase)@mat
            disp=torch.linalg.solve(A+torch.eye(2,device='cuda')*.01,B.unsqueeze(-1)).squeeze(-1)
            ans.append(disp.cpu().numpy())
        arr=np.stack(ans,axis=0)
        return np.stack([np.median(arr,axis=(1,2)),arr[:,-1].mean(1)-arr[:,0].mean(1),arr[:,:,-1].mean(1)-arr[:,:,0].mean(1)])
    for name,ims in [('target',R.targets()),('bicubic',[R.bicubic(h) for h in R.fit_hr(30)])]:
        a=np.array([shifts(i) for i in ims]);print(name,'shifts [global, vertical span, horizontal span] pairs RG,BG each dy,dx',np.median(a,0),'iqr',np.quantile(a[:,0],[.25,.75],0),flush=True)



def noise_floor():
    import numpy as np, torch
    import torch.nn.functional as F
    import resolve as R
    np.set_printoptions(precision=3,linewidth=200,suppress=True)
    def floor(images):
        vals=[]; vars=[]; mags=[]; covs=[]
        for a in images:
            x=R.to_t(a)[None]*255
            k=x.new_tensor([1.,-2,1.])
            r=F.conv2d(x,(k[:,None]*k).expand(3,1,3,3),groups=3)/6
            mean=F.avg_pool2d(x[...,1:-1,1:-1],12,6); std=F.avg_pool2d(r.square(),12,6).sqrt()
            grad=F.avg_pool2d((x[...,2:,1:-1]-x[...,:-2,1:-1]).abs()+(x[...,1:-1,2:]-x[...,1:-1,:-2]).abs(),12,6)
            cov=F.avg_pool2d(r*r.roll(1,1),12,6)/(std*std.roll(1,1)+1e-6)
            vals.append(mean.flatten().cpu().numpy());vars.append(std.flatten().cpu().numpy());mags.append(grad.flatten().cpu().numpy());covs.append(cov.flatten().cpu().numpy())
        v,s,g,c=map(np.concatenate,[vals,vars,mags,covs])
        rows=[]
        for lo in range(0,255,10):
            sel=(v>lo+.5)&(v<lo+9.5)
            sel2=sel&(g<np.percentile(g[sel],5))
            if not sel2.any(): continue
            rows.append([lo,np.percentile(g[sel],5),*np.percentile(s[sel],[.5,2,5,10]),np.median(s[sel2]),np.median(c[sel2])])
        print(np.array(rows))
    print('lo; grad05; residual .5/2/5/10; residual of smoothest; cross-channel corr')
    floor(R.targets()); print('generic');floor([R.bicubic(h) for h in R.fit_hr(32)])



def border_profiles():
    import numpy as np, cv2
    import resolve as R
    np.set_printoptions(precision=2,suppress=True,linewidth=170)
    def prof(a):
        # Compare normal gradient at each outer interface with the nearby interior.
        x=a.astype(np.float32); out=[]
        for z in [x,x[::-1],x.transpose(1,0,2),x.transpose(1,0,2)[::-1]]:
            v=z[:14,8:-8]
            dx=np.abs(np.diff(v,axis=1))[...,:].mean((1,2))
            dy=np.abs(np.diff(v,axis=0)).mean((1,2))
            ratio=dy/(.5*(dx[1:]+dx[:-1])+.3)
            out.append(np.log2((ratio[:4]+.1)/(np.median(ratio[4:])+.1)))
        return np.array(out)
    def report(name,ims):
        p=np.array([prof(a) for a in ims])
        print(name,'median rows top/bottom/left/right',np.round(np.median(p,axis=0),2),'avg',np.mean(p,axis=(0,1)),flush=True)
    T=R.targets();H=R.fit_hr(36);B=[R.bicubic(h) for h in H]
    report('target',T);report('bicubic',B)
    for mode in [cv2.BORDER_REFLECT,cv2.BORDER_REFLECT_101]:
        report('LRblur '+str(mode),[cv2.GaussianBlur(b,(5,5),.55,borderType=mode) for b in B])
        report('HRblur bicubic '+str(mode),[R.bicubic(cv2.GaussianBlur(h,(13,13),1.85,borderType=mode)) for h in H])
        blur=[cv2.GaussianBlur(h,(15,15),2.3,borderType=mode) for h in H]
        for off in [0,1,2,3]:
            report('sample offset '+str(off)+' type '+str(mode),[h[off::4,off::4] for h in blur])



import torch, numpy as np, cv2
import torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=2,suppress=True,linewidth=150)
def shade(images):
    rows=[]
    for a in images:
        x=R.to_t(a)[None]
        # Smoothed 2-D derivatives separated by 4 LR px.
        x=F.avg_pool2d(x,3,1)
        color=x[0,:,2:-2,2:-2]*255
        gx=(x[0,:,2:-2,4:]-x[0,:,2:-2,:-4])*255
        gy=(x[0,:,4:,2:-2]-x[0,:,:-4,2:-2])*255
        grad=(gx.square()+gy.square()).sqrt()
        v,w=color,color.roll(1,0)
        g,h=grad,grad.roll(1,0)
        cosine=(gx*gx.roll(1,0)+gy*gy.roll(1,0))/(g*h+.01)
        ok=(cosine>.99)&(g>2)&(h>2)&(v>w+8)&(w>2)&(v<251)
        bins=torch.tensor([0.,12,25,45,70,100,135,170,200,225,255],device='cuda')
        ids=torch.bucketize(v[ok],bins)-1
        js=torch.bucketize(w[ok],bins)-1
        val=(g[ok]/h[ok]).log()
        G=[];b=[]
        for i in range(1,10):
            for j in range(i):
                sel=(ids==i)&(js==j)
                if sel.sum()>=100:
                    row=np.zeros(10);row[i]=1;row[j]=-1
                    G.append(row);b.append(float(val[sel].median()))
        if len(G)>10:
            sol=np.linalg.lstsq(np.vstack([G,np.eye(10)*.15]),np.r_[b,np.zeros(10)],rcond=None)[0]
            rows.append(sol-sol[5])
    return np.array(rows)

import torch, numpy as np, cv2
import resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=170)
def collect(ims):
    rows=[]
    for no,img in enumerate(ims):
        x=R.to_t(img)
        parts=[]
        for z in (x,x.transpose(1,2)):
            v=z.unfold(2,11,1).permute(1,2,3,0)
            A=v[:,:,:3].mean(2);B=v[:,:,-3:].mean(2)
            stable=((v[:,:,:3]-A[:,:,None]).abs().amax((2,3))<.016)&((v[:,:,-3:]-B[:,:,None]).abs().amax((2,3))<.016)
            mask=stable&(((B-A).abs()>.11).sum(2)>=2)
            A=A[mask];B=B[mask];V=v[mask][:,3:-3]
            for i,j in [(0,1),(1,2),(0,2)]:
                a,b,zv=A[:,[i,j]],B[:,[i,j]],V[:,:,[i,j]]
                frac=(zv-a[:,None])/(b-a)[:,None]
                good=((b-a).abs().amin(1)>.12)[:,None] & ((frac>.08)&(frac<.92)).all(2)
                good&=((a[:,0]-a[:,1]).abs()+(b[:,0]-b[:,1]).abs()>.12)[:,None]
                good&=(frac[:,:,0]-frac[:,:,1]).abs()<.38
                if good.any():
                    parts.append(torch.stack([a[:,None].expand_as(zv)[good],b[:,None].expand_as(zv)[good],zv[good]],dim=1))
        if parts:
            p=torch.cat(parts)
            if len(p)>4000:p=p[torch.linspace(0,len(p)-1,4000,device='cuda').long()]
            rows.append(p)
    return rows

from pathlib import Path
import sys
import importlib.util


def recover(rows):
    x=torch.cat(rows)
    N=14
    bins=(x*N).clamp(0,N-1.e-5).long()
    frac=x*N-bins
    with torch.enable_grad():
        p=torch.zeros(N,device="cuda",requires_grad=True)
        opt=torch.optim.Adam([p],lr=.026)
        for step in range(220):
            curve=torch.cat([p.new_zeros(1),p.exp().cumsum(0)/p.exp().sum()])
            u=curve[bins]*(1-frac)+curve[bins+1]*frac
            a,b,v=u.unbind(1)
            mix=(v-a)/(b-a)
            err=mix[:,0]-mix[:,1]
            loss=(.0016+err.square()).sqrt().mean()+.0007*(p[1:]-p[:-1]).square().mean()+.0001*p.square().mean()
            opt.zero_grad();loss.backward();opt.step()
    return curve.detach().cpu().numpy()*255

def calibrate():
    T=R.targets(); target=recover(collect(T))
    target_sh=np.median(shade(T),0)
    H=R.fit_hr(35)
    kernel=np.abs((np.arange(16,dtype=np.float32)-7.5)/4)
    kernel=np.where(kernel<=1,1.5*kernel**3-2.5*kernel**2+1,-.5*kernel**3+2.5*kernel**2-4*kernel+2)
    kernel/=kernel.sum()
    S=[]
    for h in H:
        lr=cv2.sepFilter2D(h,cv2.CV_32F,kernel,kernel,borderType=cv2.BORDER_REFLECT)[2::4,2::4]
        S.append(np.clip(cv2.GaussianBlur(lr,(5,5),.55,borderType=cv2.BORDER_REFLECT)/255,0,1))
    candidates=[]
    for family,power in [('logistic',1.),('logistic',1.25),('logistic',1.4),('logistic',1.55),('logistic',1.7),('cubic',.65),('cubic',.85),('cubic',1.)]:
        def tone(x):
            if family=='logistic':
                v=x**power
                return v/(v+(1-x)**power)
            return x+power*(x*x*(3-2*x)-x)
        imgs=[np.rint(255*tone(x)).astype(np.uint8) for x in S]
        response=recover(collect(imgs))
        # Residual curvature, removing a smooth midpoint bias that varies with edge colour.
        coord=np.linspace(0,1,len(response))
        bias=4*coord*(1-coord)
        diff=response-target
        offset=np.dot(diff,bias)/np.dot(bias,bias)
        error=np.mean((diff[1:-1]-.8*offset*bias[1:-1])**2)**.5
        sh=np.median(shade(imgs),0)
        shade_error=np.mean((sh-target_sh)**2)**.5
        score=error+4*shade_error
        candidates.append((score,family,power))
        print('calibration',family,power,'curve error',round(error,3),'shading error',round(shade_error,3),'score',round(score,3),'curve',np.round(response,1),flush=True)
    _,family,power=min(candidates)
    print('SELECTED',family,power,flush=True)




import numpy as np, cv2, torch
import resolve as R
import degrade as pipe
np.set_printoptions(precision=3,suppress=True,linewidth=160)


def image_features(ims):
    # Compare different scenes at matched patch brightness, activity and spectral slope.
    data=[]
    for h in ims:
        x=R.to_t(h)
        y=.299*x[0]+.587*x[1]+.114*x[2]
        p=y.unfold(0,64,32).unfold(1,64,32).contiguous().reshape(-1,64,64)
        m=p.mean((1,2)); s=p.std((1,2))
        f=torch.fft.fftfreq(64,device='cuda')
        win=torch.hann_window(64,device='cuda')
        ps=torch.fft.fft2((p-m[:,None,None])*win[:,None]*win).abs().square()
        fy,fx=torch.meshgrid(f.abs(),f.abs(),indexing='ij')
        rad=(fx.square()+fy.square()).sqrt()
        ang=torch.minimum(fx,fy)/(torch.maximum(fx,fy)+.00001)
        def band(mask):
            return ps[:,mask].mean(1).clamp_min(1.e-12).log10()
        bins=[band((rad>=lo)&(rad<hi)) for lo,hi in [(.06,.11),(.11,.18),(.19,.26),(.27,.34),(.35,.42),(.43,.5),(.50,.57),(.58,.64),(.64,.71)]]
        edges=[band((rad>=.35)&(rad<.48)&(ang>.7))-band((rad>=.35)&(rad<.48)&(ang<.3))]
        data.append(torch.stack([m,s,*bins,*edges],1).cpu().numpy())
    return np.concatenate(data)


def cell_means(a):
    cells=[]
    for lo,hi in [(0,.23),(.23,.50),(.50,.76),(.76,1)]:
        for sl,sh in [(-1.6,-.9),(-.9,-.5),(-.5,.3)]:
            sel=(a[:,0]>=lo)&(a[:,0]<hi)&(a[:,1]>.034)&(a[:,1]<.27)&(a[:,3]-a[:,2]>=sl)&(a[:,3]-a[:,2]<sh)
            if sel.sum()<12:
                cells.append(np.full(7,np.nan));continue
            q=a[sel,4:11]
            cells.append(np.r_[np.median(np.diff(q,axis=1),axis=0),np.median(a[sel,11])])
    return np.array(cells)
def blur_audit():
    T=R.targets();H=R.fit_hr(32)
    def photo(x):
        x=np.clip(x/255,0,1)
        if pipe.CURVE=='logistic':
            a=x**pipe.STRENGTH
            x=a/(a+(1-x)**pipe.STRENGTH)
        else:
            x=x+pipe.STRENGTH*(x*x*(3-2*x)-x)
        return np.rint(x*255).astype(np.uint8)
    k=np.abs((np.arange(16,dtype=np.float32)-7.5)/4)
    k=np.where(k<=1,1.5*k**3-2.5*k**2+1,-.5*k**3+2.5*k**2-4*k+2)
    k/=k.sum()
    def resize(x):
        return cv2.sepFilter2D(x,cv2.CV_32F,k,k,borderType=cv2.BORDER_REFLECT)[2::4,2::4]
    B=[resize(h) for h in H]
    target=cell_means(image_features(T))
    for method,s in [('post',.52),('post',.55),('post',.58),('post',.61),('pre',1.8),('pre',1.95),('pre',2.1),('point',2.1),('point',2.25),('point',2.4)]:
        if method=='post':
            vals=[photo(cv2.GaussianBlur(b,(5,5),s)) for b in B]
        elif method=='pre':
            vals=[photo(resize(cv2.GaussianBlur(h.astype(np.float32),(15,15),s))) for h in H]
        else:
            vals=[photo(cv2.resize(cv2.GaussianBlur(h.astype(np.float32),(15,15),s),None,fx=.25,fy=.25,interpolation=cv2.INTER_LINEAR)) for h in H]
        diff=cell_means(image_features(vals))-target
        print('spectral test',method,s,'median signed offsets',np.nanmedian(diff,0),'median rms',np.nanmedian(np.sqrt(np.mean(diff**2,1))),flush=True)


import numpy as np, torch
import resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def filter_bounds():
    # For HR pixels in [0,1], sum(c_i * HR_i) <= sum(max(c_i,0)).
    # This yields scene-independent inequalities on neighboring pre-tone samples.
    taps=np.arange(16)-7.5
    d=np.abs(taps/4); cubic=np.where(d<1,1.5*d**3-2.5*d**2+1,-.5*d**3+2.5*d**2-4*d+2)
    cubic/=cubic.sum()
    kernels={}
    def gauss(s,r):
        v=np.exp(-.5*(np.arange(-r,r+1)/s)**2);return v/v.sum()
    for s in [.52,.55,.58,.61]:
        v=np.zeros(17);v[::4]=gauss(s,2)
        kernels['post'+str(s)]=np.convolve(cubic,v)
    for s in [1.65,1.8,1.95,2.1]:
        kernels['pre'+str(s)]=np.convolve(cubic,gauss(s,7))
    for s in [2.05,2.15,2.25,2.35,2.45]:
        kernels['point'+str(s)]=np.convolve([.5,.5],gauss(s,8))
    patterns=[[(0,1)],[(1,1)],[(-1,0),(1,0)],[(-1,0),(1,0),(0,-1),(0,1)],[(-1,1),(1,-1),(-1,-1),(1,1)]]
    tests=[(o,q) for o in patterns for q in [1.,2.,4.,8.,16.]]
    bound={}
    for name,v in kernels.items():
        base=np.pad(np.outer(v,v),4)
        bound[name]=np.array([np.maximum(base-q*np.mean([np.roll(base,(4*y,4*x),(0,1)) for y,x in off],axis=0),0).sum() for off,q in tests])
    maxima=[]
    for lr in R.targets():
        x=R.to_t(lr)
        def inv(z):
            a=z**(1/1.55);return a/(a+(1-z)**(1/1.55))
        low=inv((x-.5/255).clamp(0,1))
        high=inv((x+.5/255).clamp(0,1))
        mm=[]
        for off,q in tests:
            def peak(a,b):
                c=a[:,4:-4,4:-4]-q*sum(torch.roll(b,(y,x),(1,2))[:,4:-4,4:-4] for y,x in off)/len(off)
                return float(c.max())
            mm.append(max(peak(low,high),peak(1-high,1-low)))
        maxima.append(mm)
    m=np.max(maxima,0)
    print('observed support maxima sorted by pattern',m.reshape(5,-1),flush=True)
    for name,b in bound.items():
        diff=np.array(maxima)-b
        print('support',name,'worst violation',round(float(diff.max()),4),'images violating by .01',int((diff.max(1)>.01).sum()),'bounds minus peak',np.round((b-m).reshape(5,-1)[:,:3],3),flush=True)


import numpy as np,torch,cv2
import torch.nn.functional as F
import resolve as R
from degrade import degrade
np.set_printoptions(precision=3,linewidth=170,suppress=True)
def flat_check():
    # Inspect local constant backgrounds and high-pass floors in equally smooth tiles.
    t=R.targets()
    for i in [10,12,17]:
        a=t[i]
        for y,x in [(4,4),(4,a.shape[1]-36),(a.shape[0]-36,4)]:
            z=a[y:y+32,x:x+32].astype(float)
            print('corner',i,'mean/std',z.mean((0,1)),z.std((0,1)),'diff abs',np.abs(np.diff(z,axis=0)).mean((0,1)),flush=True)
    for lab,images in [('target',t),('sim',[degrade(h) for h in R.fit_hr(40)])]:
        v=[]
        k=torch.tensor([1.,-2.,1.],device='cuda')
        for a in images:
            x=R.to_t(a)[None]*255
            r=F.conv2d(x,(k[:,None]*k).expand(3,1,3,3),groups=3)/6
            mean=F.avg_pool2d(x[...,1:-1,1:-1],12,6)
            std=F.avg_pool2d(r.square(),12,6).sqrt()
            grad=F.avg_pool2d((x[...,2:,1:-1]-x[...,:-2,1:-1]).abs()+(x[...,1:-1,2:]-x[...,1:-1,:-2]).abs(),12,6)
            corr=F.avg_pool2d(r*r.roll(1,1),12,6)/(std*std.roll(1,1)+.00001)
            v.append(torch.stack([mean.flatten(),grad.flatten(),std.flatten(),corr.flatten()],1).cpu().numpy())
        v=np.concatenate(v)
        for lo,hi in [(3,20),(20,80),(80,180),(180,245)]:
            for g0,g1 in [(.25,1.25),(1.25,2.5),(2.5,4)]:
                sel=(v[:,0]>lo)&(v[:,0]<hi)&(v[:,1]>g0)&(v[:,1]<g1)
                if sel.sum()>30:
                    print(lab,'intensity',lo,'gradient',g0,'n',sel.sum(),'resid p10/50',np.percentile(v[sel,2],[10,50]),'median cross-channel corr',np.median(v[sel,3]),flush=True)

if __name__ == "__main__":
    profile_sources()
    histograms_and_edges()
    compare_edges()
    tile_spectra()
    measure_channel_shifts()
    noise_floor()
    border_profiles()
    calibrate()
    blur_audit()
    filter_bounds()
    flat_check()

