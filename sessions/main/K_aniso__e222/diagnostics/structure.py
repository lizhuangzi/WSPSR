import resolve as R, torch, numpy as np
import torch.nn.functional as F
import cv2
np.set_printoptions(precision=3,suppress=True,linewidth=180)
cv2.setNumThreads(1)
ts=R.targets()
bs=[R.bicubic(h) for h in R.fit_hr(32)]
def summarize(imgs,label):
    sp=[]; levels=[]; radials=[]; flats=[]; lumhs=[]; edge=[]; phase=[]; whiten=[]; noises=[]
    for i,im in enumerate(imgs):
        x=R.to_t(im)*255
        y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
        h,w=y.shape
        yy=torch.linspace(-1,1,h,device='cuda')[:,None];xx=torch.linspace(-1,1,w,device='cuda')[None,:]
        rad=(xx.square()+yy.square()).sqrt()
        radials.append([[float(torch.quantile(y[(rad>=r)&(rad<r+.25)],q)) for r in np.arange(0,1.4,.25)] for q in [.5,.995]])
        hist=torch.stack([torch.bincount(c.flatten().round().long(),minlength=256) for c in x])
        levels.append(hist.cpu().numpy())
        # Gather power along the two axes and diagonals for overlapping tiles.
        patches=y.unfold(0,64,32).unfold(1,64,32).flatten(0,1)
        window=torch.hann_window(64,device='cuda')
        ft=torch.fft.fft2((patches-patches.mean((1,2),keepdim=True))*window[None,None,:]*window[None,:,None])
        power=ft.abs().square()
        power=power/(power[:,1:5,1:5].mean((1,2))[:,None,None]+1)
        f=torch.fft.fftfreq(64,device='cuda').abs()
        curves=[]
        for kind in range(4):
            curve=[]
            for j in range(1,9):
                band=((f>= (j-.5)/16) & (f< (j+.5)/16))
                if kind==0: mask=(f[:,None]<.065)&band[None,:]
                if kind==1: mask=(f[None,:]<.065)&band[:,None]
                if kind==2: mask=band[:,None]&band[None,:]
                if kind==3: mask=(f[:,None].square()+f[None,:].square()).sqrt().sub(j/16).abs()<.03125
                curve.append(float(torch.log10(power[:,mask].mean(1)+1e-9).median()))
            curves.append(curve)
        sp.append(curves)
        # Local Hessian noise on least textured tiles; signed channel and spatial correlation.
        p=x.unfold(1,8,8).unfold(2,8,8).permute(1,2,0,3,4).reshape(-1,3,8,8)
        hp=p[:,:,1:,1:]+p[:,:,:-1,:-1]-p[:,:,1:,:-1]-p[:,:,:-1,1:]
        mu=p.mean((1,2,3)); sigma=hp.square().mean((1,2,3)).sqrt()/2
        ix=sigma.argsort()[:max(8,len(p)//25)]
        hpflat=hp[ix].permute(1,0,2,3).reshape(3,-1)
        cov=(hpflat@hpflat.T/hpflat.shape[1])/4
        noises.append(cov.cpu().numpy())
        flats.append([float(torch.quantile(sigma,q)) for q in [.01,.03,.1,.25,.5]])
        # Bright near-neutral pixels, plateau colors, spatial distribution of bright signal.
        bright=x.amin(0)>x.amin(0).quantile(.99)
        coords=[float(rad[bright].mean()),float((x[0]-x[1])[bright].median()),float((x[2]-x[1])[bright].median())] if bright.any() else [0]*3
        whiten.append(coords)
        if label=='target':
            print('img',i,'top codes',[torch.topk(c,4).indices.tolist() for c in hist], 'max',[int(c.max()) for c in x],'white',np.round(coords,2),'radial 99.5',np.round(radials[-1][1],1),'flat sigma',np.round(flats[-1],2))
    print(label,'curves', np.round(np.mean(sp,0),3),'radial',np.median(radials,axis=0),'flat SD',np.median(flats,axis=0),'cov',np.median(noises,axis=0))
    print(label,'hist',np.round(np.sum(levels,axis=(0,1))/1000,1))
    return np.mean(sp,0)
a=summarize(ts,'target'); b=summarize(bs,'bicubic')
print('target minus bicubic spectral shape',np.round((a-a[:,:1])-(b-b[:,:1]),3))
# Contact sheet only for visual inspection; all resize operations take place here.
def sheet(images):
    rows=[]
    for i in range(0,20,4):
        cells=[]
        for im in images[i:i+4]:
            cell=cv2.resize(im,(204,144),interpolation=cv2.INTER_AREA)
            cells.append(cell)
        rows.append(np.concatenate(cells,axis=1))
    return np.concatenate(rows,axis=0)
cv2.imwrite("work/source_sheet.jpg",sheet(ts)[:,:,::-1])

