import os, torch, numpy as np
import torch.nn.functional as F
import resolve as R

def features(im):
    x=R.to_t(im)
    y=(x*torch.tensor([.299,.587,.114],device="cuda")[:,None,None]).sum(0)
    patches=y.unfold(0,64,32).unfold(1,64,32).flatten(0,1)
    win=torch.hann_window(64,device="cuda")
    p=torch.fft.fft2((patches-patches.mean((1,2),keepdim=True))*win[None,:,None]*win[None,None,:]).abs().square()
    freq=torch.fft.fftfreq(64,device="cuda")
    yy,xx=torch.meshgrid(freq,freq,indexing='ij')
    out=[]
    strength=patches.std((1,2))
    sel=strength>strength.quantile(.3)
    for axis in (0,1,2,3):
        along,across=[(xx,yy),(yy,xx),((xx+yy)*.5,(xx-yy)*.5),((xx-yy)*.5,(xx+yy)*.5)][axis]
        bands=[]
        for j in (1,2,3,4,5,6,7,8):
            mask=((along.abs()-j/16).abs()<=.025)&(across.abs()<.055)
            bands.append(p[:,mask].mean(1))
        pp=torch.stack(bands,1)
        out.extend((torch.log10((pp[:,2:]+1e-7)/(pp[:,:2].mean(1,keepdim=True)+1e-7))[sel]).median(0).values.tolist())
    # A second statistic weights the strongest edges, as the ordinary full-image spectrum does.
    pp=p.mean(0)
    r=(yy.square()+xx.square()).sqrt()
    ref=pp[(r>.025)&(r<.08)].mean()
    out.extend([float(torch.log10((pp[(r>lo)&(r<hi)].mean()+1e-8)/(ref+1e-8))) for lo,hi in ((.16,.24),(.24,.32),(.32,.40),(.4,.5),(.5,.7))])
    return np.array(out)
def fit():
    template=open('work/kernel_family.py').read()
    hs=R.fit_hr(32)
    # Average several 1024x1024 spatial samples across the fitting scenes.
    hs=[np.ascontiguousarray(h[(h.shape[0]-min(1024,h.shape[0]//8*8))//16*8:][:min(1024,h.shape[0]//8*8),(h.shape[1]-1024)//16*8:][:,:1024]) for h in hs]
    ts=R.targets()
    def center(t):
        hh=min(t.shape[0],256);ww=min(t.shape[1],256)
        y=(t.shape[0]-hh)//2;x=(t.shape[1]-ww)//2
        return t[y:y+hh,x:x+ww]
    targ=np.stack([features(center(t)) for t in ts]); std=np.maximum(.15,targ.std(0))
    weights=np.array([1]*12+[.65]*12+[2.0]*5)
    def score(z):
        delta=(z-targ.mean(0))/std
        return np.average(np.sqrt(1+delta**2)-1,weights=weights)
    def simulate(sx,sy,mix):
        code=template.replace('kernel(1.65,1.0)',f'kernel({sx},{mix})').replace('kernel(1.3,1.0)',f'kernel({sy},{mix})')
        scope={}
        exec(code,scope)
        ff=np.stack([features(scope['degrade'](h)) for h in hs])
        return score(ff.mean(0)),code,ff
    best=(float('inf'),)
    print('target axes',np.round(targ[:,:24].mean(0).reshape(4,6),3),flush=True)
    for mix,sx,sy in [(0.,1.5,1.5)]+[(m,a,b) for m in (.55,1.) for a in (1.55,1.8,2.05,2.3) for b in (1.15,1.4,1.65,1.9)]:
        val,code,ff=simulate(sx,sy,mix)
        print("kernel",mix,sx,sy,round(val,5),flush=True)
        if val<best[0]: best=(val,code,mix,sx,sy,ff)
    print("chosen",best[2:5],"synthetic-target means",np.round(best[5].mean(0)-targ.mean(0),3),flush=True)
    open("work/axis_candidate.py","w").write(best[1])
    return best[2:5]

if __name__ == "__main__":
    fit()

