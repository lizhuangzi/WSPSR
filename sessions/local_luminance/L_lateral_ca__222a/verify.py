"""Full-frame held-out validation, plus independent field/cycle checks on the source."""
import torch
import numpy as np
import resolve as R
from degrade import degrade
def displacement(img):
    x=R.to_t(img)
    _,h,w=x.shape
    n=48
    tiles=x.unfold(1,n,32).unfold(2,n,32)
    ny,nx=tiles.shape[1:3]
    t=tiles.permute(1,2,0,3,4).reshape(-1,3,n,n)
    win=torch.hann_window(n,device='cuda')
    z=torch.fft.fft2((t-t.mean((-2,-1),keepdim=True))*win[:,None]*win[None,:])
    f=torch.fft.fftfreq(n,device='cuda')
    v,u=torch.meshgrid(f,f,indexing='ij')
    active=(u.square()+v.square()>.07**2)&(u.square()+v.square()<.32**2)
    y,x=torch.meshgrid(torch.arange(ny,device='cuda')*32+23.5-(h-1)/2,
                       torch.arange(nx,device='cuda')*32+23.5-(w-1)/2,indexing='ij')
    phase=(x.flatten()[:,None]*u[active]+y.flatten()[:,None]*v[active])
    cross=(z[:,[0,2]]*z[:,1:2].conj())[...,active]
    cross=cross/(cross.abs()+.0001)
    rates=torch.arange(-.005,.01701,.00025,device='cuda')
    scores=[]
    for k in rates:
        e=torch.exp(2j*torch.pi*k*phase)
        scores.append(torch.stack([(cross[:,0]*e).real.mean(),(cross[:,1]*e.conj()).real.mean()]))
    return rates[torch.stack(scores).argmax(0)].cpu().numpy()*100



def reflected_border_test(images):
    K=14
    stats={}
    for a in images:
        t=R.to_t(a)[2]*255
        for k,z in enumerate((t,t.flip([1]),t.T,t.T.flip([1]))):
            shape=z.shape[-1],k%2
            if shape not in stats:stats[shape]=torch.zeros((K,K),device='cuda',dtype=torch.float64)
            data=z[5:-5,:K].double()
            centered=data-data.mean(1,keepdim=True)
            stats[shape]+=(centered.T@centered)/len(centered)
    rates=torch.arange(.0105,.012501,.000025,dtype=torch.float64,device='cuda')
    x=torch.arange(K,device='cuda')
    i=torch.arange(K+6,device='cuda')
    total=[]
    for border in ['reflect101','reflect','clamp']:
        for mode in ['linear','cvlinear','cubic','cvcubic']:
            for offset in [0,.5]:
                acc=torch.zeros_like(rates)
                for (w,reverse),gram in stats.items():
                    center=(w-1)*.5+offset*(1-2*reverse)
                    pos=x[None,:]+rates[:,None]*(x[None,:]-center)
                    if mode.startswith('cv'):pos=(pos*32).round()/32.
                    idx=pos.floor().long()[...,None]+torch.arange(-1,3,device='cuda')
                    dist=(idx-pos[...,None]).abs()
                    if mode.endswith('cubic'):
                        a=-.75
                        coeff=torch.where(dist<1,(a+2)*dist**3-(a+3)*dist**2+1,
                                          a*dist**3-5*a*dist**2+8*a*dist-4*a)
                    else:coeff=(1-dist).clamp_min(0)
                    if border=='reflect101':idx=idx.abs()
                    elif border=='reflect':idx=torch.maximum(idx,-idx-1)
                    else:idx=idx.clamp_min(0)
                    mat=((idx[...,None]==i)*coeff[...,None]).sum(2)
                    u,s,v=torch.linalg.svd(mat)
                    # Restrict to the completely redundant directions.
                    null=u*(s[:,None,:]<1e-8)
                    n=(s<1e-8).sum(1)
                    err=torch.einsum('bik,ij,bjk->b',null,gram,null)/n.clamp_min(1)
                    acc+=torch.where(n>=1,err,1e4)
                ix=acc.argmin()
                total.append((float(acc[ix]/(len(images)*4))**.5,border,mode,offset,float(rates[ix])))
    print('RMS in redundant dimensions, boundary, interpolation, center shift and scale slope')
    print(sorted(total)[:12],flush=True)

def range_test(images):
    import torch.nn.functional as F
    extrema = []
    violations = []
    for image in images:
        y = R.to_t(image)[1]*255
        y = F.pad(y[None,None],(22,)*4,mode='reflect')[0,0]
        offset = torch.arange(-4,5,device='cuda')
        gaussian = (-.5*(offset/.525).square()).exp()
        gaussian = gaussian/gaussian.sum()
        def response(n):
            f = torch.fft.fftfreq(n,device='cuda')[:,None]
            return (gaussian*torch.cos(2*torch.pi*f*offset)).sum(1)
        h,w = y.shape
        inverse = 1/(response(h)[:,None]*response(w)[None,:])
        noise_bound = .5*torch.fft.ifft2(inverse).real.abs().sum()
        unblurred = torch.fft.ifft2(torch.fft.fft2(y)*inverse).real[30:-30,30:-30]
        excess = torch.maximum(-unblurred,unblurred-255)
        extrema.append(float(excess.max()))
        violations.append(int((excess>noise_bound+.04).sum()))
    print('inverse range bound, largest excursion, count, images',
          round(float(noise_bound),3),round(max(extrema),3),sum(violations),
          sum(n>0 for n in violations),flush=True)


def run():
    from adapt import prewarp, SCALES
    import torch.nn.functional as F
    sample=R.fit_hr(1)[0]
    for h,w in [(8,8),(32,40),(128,224)]:
        a=np.ascontiguousarray(sample[:h,:w])
        lr=degrade(a)
        assert lr.shape==(h//4,w//4,3) and lr.dtype==np.uint8
        pre=prewarp(R.to_t(a)[None])[0]
        y,x=torch.meshgrid(torch.linspace(-1,1,h//4,device='cuda'),
                           torch.linspace(-1,1,w//4,device='cuda'),indexing='ij')
        grid=torch.stack((x,y),-1)[None]*pre.new_tensor(SCALES)[:,None,None,None]
        rendered=R.to_img(F.grid_sample(pre[:,None],grid,align_corners=True,padding_mode='reflection')[:,0])
        assert np.max(np.abs(lr.astype(int)-rendered))<=1
    R.compare(degrade,30)
    reflected_border_test(R.targets())
    range_test(R.targets())
    net=R.load()
    ck=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(ck,strict=True)
    assert all(v.isfinite().all() for v in ck.values())
    del ck
    base=R.load()
    for m in (net,base):m.to(memory_format=torch.channels_last)
    def predict(m,lr):
        return m(R.to_t(lr)[None].contiguous(memory_format=torch.channels_last))[0].float()
    rows=[]
    for a in R.fit_hr()[38:]:
        h,w=a.shape[:2];a=np.ascontiguousarray(a[:h//8*8,:w//8*8])
        t=R.to_t(a)
        b,s=R.bicubic(a),degrade(a)
        row=[R.psnr_y(predict(m,lr),t) for m in (base,net) for lr in (b,s)]
        rows.append(row)
    rows=np.array(rows)
    print('full-frame baseline/edited, clean/source',rows.round(3))
    print('means',rows.mean(0).round(3),'individual deltas',(rows[:,2:]-rows[:,:2]).round(3),flush=True)
    real=[]
    for a in R.targets():
        row=[]
        for m in (base,net):
            sr=R.to_img(predict(m,a))
            pred=R.to_t(degrade(sr));t=R.to_t(a)
            row.extend([R.psnr_y(pred,t),float((pred-t).abs().mean()*255),*displacement(R.bicubic(sr))])
        real.append(row)
    values=np.array(real)
    print('cycle PSNR/MAE and red/blue registration %, base/edited')
    for label,v in [('all',values),('fitting',values[:15]),('untouched',values[15:])]:
        print(label,'means',v.mean(0).round(3),'medians',np.median(v,0).round(3))
    print('all cycle dB deltas',(values[:,4]-values[:,0]).round(2))
if __name__=='__main__':run()






