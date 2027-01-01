import torch, numpy as np,resolve as R,torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=3,suppress=True)
safe=torch.load('work/step5000.pt',map_location='cuda',weights_only=True)
latest=torch.load('submission/edited.pt',map_location='cuda',weights_only=True)
net=R.load()
hs=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for h in R.fit_hr()[36:]]
bics=[R.to_t(R.bicubic(h))[None] for h in hs]
srcs=[R.to_t(degrade(h))[None] for h in hs]
real=[R.to_t(t)[None] for t in R.targets()]
def mix(mode,a):
    net.load_state_dict(latest)
    for n,p in net.named_parameters():
        delta=p-safe[n]
        if mode=='dc' and p.ndim==4:delta=delta.mean((2,3),keepdim=True)
        p.data.sub_(a*delta)
def measure():
    sc=[]
    for i,(im,src,h) in enumerate(zip(bics,srcs,hs)):
        b=[]
        for v in [im,src]:
            if i==7 and v is im:
                z=net(v)[0]
                sky_db=R.psnr_y(z,R.to_t(h))
                # Quantify which local evidence levels still receive an edit.
                diff=(F.avg_pool2d(z[None],4,4)-v).abs().mean(1,keepdim=True)*255
                e=(v-F.avg_pool2d(F.pad(v,(1,1,1,1),'reflect'),3,1)).square().mean(1,keepdim=True)
                e=F.avg_pool2d(F.pad(e,(10,10,10,10),'reflect'),21,1).sqrt()*255
                print('sky dB',round(sky_db,2),'avg |edit| by detail',[(round(float(diff[(e>=lo)&(e<hi)].mean()),2),int(((e>=lo)&(e<hi)).sum())) for lo,hi in [(0,.3),(.3,.6),(.6,1.2),(1.2,2.5),(2.5,99)]])
            y,x=[(n-100)//2 for n in v.shape[-2:]]
            b.append(R.psnr_y(net(v[:,:,y:y+100,x:x+100])[0],R.to_t(h[4*y:4*y+400,4*x:4*x+400]),20))
        sc.append(b)
    scores=[]
    for t in real:
        y,x=[(n-100)//2 for n in t.shape[-2:]]
        v=t[:,:,y:y+100,x:x+100]
        sr=net(v)[0]
        scores.append(R.psnr_y(R.to_t(degrade(R.to_img(sr))),v[0],5))
    print('crop ordinary,source',np.mean(sc,0),'cycle',np.mean(scores),flush=True)
for mode,a in [('blend',0),('blend',.25),('blend',.5),('blend',.75),('dc',.75),('dc',1),('blend',1)]:
    print(mode,a,flush=True);mix(mode,a);measure()

