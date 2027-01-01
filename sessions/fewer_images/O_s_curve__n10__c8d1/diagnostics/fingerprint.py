import torch,numpy as np,torch.nn.functional as F
import resolve as R
from degrade import degrade
import torch,resolve as R,numpy as np
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True)
def edges(images):
    out=[]
    for im in images:
        x=R.to_t(im)
        for x in [x,x.transpose(1,2)]:
            p=x.unfold(-1,12,2).permute(1,2,3,0).reshape(-1,12,3)
            a=p[:,:3].mean(1); b=p[:,-3:].mean(1)
            ok=((p[:,:3]-a[:,None]).abs().amax((1,2))<.03)&((p[:,-3:]-b[:,None]).abs().amax((1,2))<.03)
            p=p[ok&((a-b).abs()>.14).sum(1).ge(2)&((a-b).abs().amax(1)>.3)]
            out.append(p)
    return torch.cat(out)
def solve(data):
    rates=torch.zeros(24,device='cuda',requires_grad=True)
    torch.manual_seed(3)
    for step in range(550):
        if step in [0,400]: opt=torch.optim.Adam([rates],lr=.013 if step==0 else .004)
        p=data[torch.randint(len(data),(1024,),device='cuda')]
        with torch.enable_grad():
            slopes=rates.exp()
            ys=F.pad(slopes.cumsum(0),(1,0))
            ys=ys/ys[-1]
            v=(p*24).clamp(0,23.99999)
            i=v.long()
            y=ys[i]+(v-i)*(ys[i+1]-ys[i])
            a=y[:,:3].mean(1); b=y[:,-3:].mean(1)
            d=b-a
            sel=(p[:,-3:].mean(1)-p[:,:3].mean(1)).abs().argmax(1)
            t=((y[:,3:-3]-a[:,None])/torch.where(d.abs()<.01,1,d)[:,None]).gather(2,sel[:,None,None].expand(-1,6,1))
            pred=(a[:,None]+t*d[:,None]).clamp(0,.999999)
            j=(torch.searchsorted(ys.detach(),pred.detach().contiguous())-1).clamp(0,23)
            pred=(j+(pred-ys[j])/(ys[j+1]-ys[j]))/24
            err=(pred-p[:,3:-3]).square().mean((1,2)).add(1e-7).sqrt()
            loss=err.add(.012).log().mean()+.035*rates.diff(n=2).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    print('inv steps',ys.detach().cpu().numpy(),flush=True)

np.set_printoptions(precision=3,suppress=True,linewidth=190)
torch.manual_seed(11)
hr=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for h in R.fit_hr()[:30]]
def stats(images):
    allstats=[];border=[]
    for im in images:
        x=R.to_t(im)
        y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
        # Windowed local spectra, normalized to remove scene contrast.
        p=y.unfold(0,48,24).unfold(1,48,24).reshape(-1,48,48)
        w=torch.hann_window(48,device='cuda')
        pow=(torch.fft.fft2((p-p.mean((1,2),keepdim=True))*w[None,:,None]*w).abs()**2).clamp_min(1e-12)
        f=torch.fft.fftfreq(48,device='cuda')
        r=(f[:,None]**2+f**2).sqrt()
        pv=torch.stack([pow[:,(r>=a)&(r<a+.05)].mean(1).log10() for a in np.arange(.1,.66,.05)],1)
        s=p.std((1,2))>.025
        allstats.append((pv[s]-pv[s,3,None]).median(0).values)
        b=[]
        for t in (x,x.transpose(1,2)):
            d=t.diff(1,2).abs().mean((0,1))
            b.append(torch.cat([d[:4]/d[4:16].mean(),d[-4:].flip([0])/d[-16:-4].mean()]))
        border.append(torch.stack(b))
    aa=torch.stack(allstats)
    print('spectrum',aa.mean(0).cpu().numpy(), 'se', (aa.std(0)/len(aa)**.5).cpu().numpy())
    print('border',torch.stack(border).median(0).values.cpu().numpy())
def model(h, blur=2.7,g=1.7,shift=-.18,where='after'):
    x=R.to_t(h)[None]
    tone=lambda x:torch.sigmoid(g*torch.logit(x.clamp(1e-7,1-1e-7))+shift)
    if where=='before': x=tone(x)
    t=torch.arange(-9,11,device='cuda')-.5
    k=torch.exp(-.5*(t/blur)**2);k=k/k.sum()
    x=F.pad(x,(8,8,8,8),'replicate')
    x=F.conv2d(x,k.view(1,1,1,-1).expand(3,1,1,-1),stride=(1,4),groups=3)
    x=F.conv2d(x,k.view(1,1,-1,1).expand(3,1,-1,1),stride=(4,1),groups=3)
    return R.to_img((tone(x) if where=='after' else x)[0])
for tag,images in [('real',R.targets()),('model',[degrade(h) for h in hr]),('linear',[model(h,g=1,shift=0) for h in hr]),('before',[model(h,where='before') for h in hr]),('bicubic',[R.bicubic(h) for h in hr])]:
    print(tag,flush=True); stats(images);solve(edges(images))


