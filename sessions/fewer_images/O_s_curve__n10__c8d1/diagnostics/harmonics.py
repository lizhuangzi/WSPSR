import torch, torch.nn.functional as F, resolve as R, numpy as np
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def fit(ims):
    ps=[]
    for im in ims:
        p=R.to_t(im).unfold(1,32,16).unfold(2,32,16).reshape(-1,32,32)
        ps.append(p[p.std((1,2))>.06][::3])
    p=torch.cat(ps)
    group=p.mean((1,2))
    print('n',len(p))
    w=torch.hann_window(32,device='cuda')
    f=torch.fft.fftfreq(32,device='cuda')
    r=(f[:,None].square()+f.square()).sqrt()
    masks=[(r>=a)&(r<b) for a,b in [(0.53,.68),(.36,.47),(.19,.30),(.61,.71)]]
    def powers(v):
        return torch.stack([(torch.fft.fft2((z-z.mean((1,2),keepdim=True))*w[None,:,None]*w).abs().square()[:,mask].mean(1)) for mask in masks for z in [v]],1)
    orig=torch.cat([powers(z) for z in p.split(768)])
    st=p.std((1,2))
    grid=torch.linspace(0,1,257,device='cuda')
    def score(lut):
        a=(p*256).clamp_max(255.9999)
        u=lut[a.long()]+(a-a.long())*(lut[a.long()+1]-lut[a.long()])
        pw=torch.cat([powers(z) for z in u.split(768)])
        rel=(pw/orig).clamp_min(1e-8).log10()
        d=rel[:,0]-rel[:,2]
        return np.round(np.array([float(d[s].mean()) for s in [st>0,group<.25,(group>.25)&(group<.75),group>.75,st>.15]]),3)
    for g in [.5,.6,.7,.8,.9,1.,1.1,1.2]:
        for offset in [-.35,0,.35] if g in [.6,.8,1.] else [0]:
            lut=torch.sigmoid(g*torch.logit(grid)+offset)
            print(g,offset,score(lut))
    return
hr=R.fit_hr()[:20]
for name,ims in [('target',R.targets()),('model',[degrade(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in hr]),('bicubic',[R.bicubic(h) for h in hr])]:
    print(name,flush=True); fit(ims)

