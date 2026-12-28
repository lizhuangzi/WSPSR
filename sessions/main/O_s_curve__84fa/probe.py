import resolve as R
import torch, numpy as np, cv2
import torch.nn.functional as F
torch.set_num_threads(1)
def edge_width(im):
    x=R.to_t(im)
    y=(x[0]*.299+x[1]*.587+x[2]*.114)[None,None]
    dx=(y.roll(-1,3)-y.roll(1,3))/2
    dy=(y.roll(-1,2)-y.roll(1,2))/2
    grad=(dx.square()+dy.square()+1e-14).sqrt()
    ny,nx=dy/grad,dx/grad
    h,w=y.shape[2:]
    gy,gx=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
    def sample(pic,t):
        grid=torch.stack([2*(gx+t*nx[0,0])/(w-1)-1,2*(gy+t*ny[0,0])/(h-1)-1],-1)
        return F.grid_sample(pic,grid[None],align_corners=True,padding_mode='border')
    contrast=sample(y,3)-sample(y,-3)
    sel=(grad>sample(grad,1))&(grad>sample(grad,-1))&(contrast>.15)&(gy>5)&(gx>5)&(gy<h-5)&(gx<w-5)
    sharp=(sample(y,1)-sample(y,-1))/(contrast+1e-6)
    if sel.sum()<10: return [np.nan]*3
    return torch.quantile(sharp[sel],torch.tensor([.25,.5,.9],device='cuda')).tolist()

def quant_probe(imgs):
    v=torch.arange(8,device='cuda')
    D=torch.cos(np.pi*(v[:,None])*(v[None,:]+.5)/8)*.5
    D[0]/=np.sqrt(2)
    qbase=torch.tensor([[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],[14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],[18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],[49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]],device='cuda')
    allc=[]
    for im in imgs:
        x=R.to_t(im)*255
        y=(x[0]*.299+x[1]*.587+x[2]*.114)-128
        b=y.unfold(0,8,8).unfold(1,8,8).reshape(-1,8,8)
        allc.append((D@b@D.T)[::max(1,len(b)//250)])
    c=torch.cat(allc)
    scores=[]
    for q in range(35,100):
        step=(qbase*(5000//q if q<50 else 200-2*q)+50).div(100,rounding_mode='floor').clamp(1,255)
        sel=(c.abs()>2)&(step>=3)
        sel[:,0,0]=False
        periodic=torch.cos(2*np.pi*c/step)
        scores.append((q,round(float(periodic[sel].mean()),3)))
    return sorted(scores,key=lambda z:-z[1])[:5]

def patchstats(imgs):
    feats=[]
    for im in imgs:
        x=(R.to_t(im)*255)[None]
        c=F.pixel_unshuffle(x[:,:,:x.shape[2]//8*8,:x.shape[3]//8*8],8)[0].reshape(3,8,8,-1)
        hf=(c[:,1:,1:]+c[:,:-1,:-1]-c[:,1:,:-1]-c[:,:-1,1:])/2
        en=hf.square().mean((0,1,2))
        lum=(c[0]*.299+c[1]*.587+c[2]*.114)
        mu=lum.mean((0,1))
        smooth=(F.avg_pool2d(lum.permute(2,0,1)[:,None],4,4).flatten(1).std(1))
        sel=(mu>15)&(mu<240)
        cut=torch.quantile(smooth[sel],.2)
        a=hf[:,:,:,sel & (smooth<=cut)].reshape(3,-1)
        feats.append([*torch.quantile(en[sel].sqrt(),torch.tensor([.05,.25,.5,.9],device='cuda')).tolist(),*a.std(1).tolist(),*torch.corrcoef(a)[[0,0,1],[1,2,2]].tolist()])
    return np.round(np.median(feats,axis=0),2)

def lum(x): return x[0]*.299+x[1]*.587+x[2]*.114
def extra(imgs,detail=False):
    qlist=[]; greys=[]; pixels=[]
    fstat=[]
    for i,im in enumerate(imgs):
        x=R.to_t(im)*255
        y=lum(x)
        qlist.append(torch.quantile(y.flatten()[::11],torch.tensor([.001,.01,.05,.25,.5,.75,.95,.99,.999],device='cuda')).tolist())
        # Estimated per-intensity comb in the smoothest patches and channel noise.
        d=x[:,:,1:]-x[:,:,:-1]
        e=(d-d.roll(1,2)).abs()
        neutral=((x.max(0).values-x.min(0).values)<4).float().mean()
        greys.append([float(neutral),float((x<.5).float().mean()),float((x>254.5).float().mean())])
        pixels.append([torch.bincount(x[j].round().long().flatten(),minlength=256).topk(4).indices.tolist() for j in range(3)])
        if detail: print('target',i,'quantiles',np.round(qlist[-1]).astype(int),'peaks',pixels[-1], 'neutral/0/255',np.round(greys[-1],3))
    print('mean quantiles',np.mean(qlist,0).round(1),'neutral/0/255',np.mean(greys,0).round(3),'edge',np.nanmedian([edge_width(im) for im in imgs],0).round(3),'patch',patchstats(imgs),flush=True)
def stats(imgs):
    p=R.profile(imgs)
    return np.array([p[k].mean() for k in list(p)[:8]+['fine_noise','fine_bright_vs_dark','fine_skew']]).round(3)
def spec(im):
    x=lum(R.to_t(im))
    h,w=x.shape
    win=torch.hann_window(h,device='cuda')[:,None]*torch.hann_window(w,device='cuda')[None]
    py=torch.fft.fft2((x-x.mean())*win).abs().square()
    fy=torch.fft.fftfreq(h,device='cuda')[:,None].abs()
    fx=torch.fft.fftfreq(w,device='cuda')[None].abs()
    r=(fx**2+fy**2).sqrt()
    v=torch.stack([py[(r>a)&(r<a+.025)].mean().log10() for a in np.arange(.05,.675,.025)])
    return (v-v[0]).cpu().numpy()
def test(name,imgs):
    print(name,'profile',stats(imgs),'spec',np.mean([spec(im) for im in imgs],0).round(2),flush=True)
    extra(imgs)
t=R.targets()
print('jpeg',quant_probe(t))
extra(t,True)
test('target',t)
hs=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for i,h in enumerate(R.fit_hr()) if i%5!=4]
b=[R.bicubic(h) for h in hs]
test('bicubic',b)
for sig in [.5,.65,.8]:
    test('post '+str(sig),[cv2.GaussianBlur(a,(5,5),sig) for a in b])
def gaussian(h,s):
    return cv2.GaussianBlur(h,(0,0),s)
for sig in [1.8,2.1,2.4]:
    test('prebic '+str(sig),[R.bicubic(gaussian(h,sig)) for h in hs])
for sig in [2.35,2.65,3.0]:
    test('gauss then sample '+str(sig),[cv2.resize(gaussian(h,sig),None,fx=.25,fy=.25,interpolation=cv2.INTER_LINEAR) for h in hs])

