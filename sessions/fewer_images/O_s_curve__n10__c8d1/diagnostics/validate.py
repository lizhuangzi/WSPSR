import numpy as np, torch, resolve as R
import torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=2,suppress=True,linewidth=180)
def center(im,size=128,where=(.5,.5)):
    y,x=(int((n-size)*f) for n,f in zip(im.shape[:2],where))
    return np.ascontiguousarray(im[y:y+size,x:x+size]), y,x
def make_set():
    rows=[]
    for i,h in enumerate(R.fit_hr()[36:]):
        h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        for name,im in [('source',degrade(h)),('bicubic',R.bicubic(h))]:
            for loc in [(.22,.38),(.73,.69)]:
                lr,y,x=center(im,where=loc)
                rows.append((i,name,lr,h[4*y:4*y+512,4*x:4*x+512]))
    for i,t in enumerate(R.targets()):
        for loc in [(.22,.38),(.73,.69)]:
            rows.append((i,'target',center(t,where=loc)[0],None))
    return rows
def measure(net,rows,objective):
    out={}
    for i,name,lr,h in rows:
        sr=net(R.to_t(lr)[None])[0].float().clamp(0,1)
        if h is not None:
            a=R.psnr_y(sr,R.to_t(h),border=32)
        else:
            cy=lambda x:(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
            a=R.psnr_y(R.to_t(degrade(R.to_img(sr))),R.to_t(lr),border=8)
            low=F.avg_pool2d(sr,4,4)
            delta=(cy(low)-cy(R.to_t(lr)))[8:-8,8:-8]
            if objective:
                inp=cy(R.to_t(lr))[8:-8,8:-8]
                for j,(lo,hi) in enumerate([(.05,.18),(.3,.45),(.65,.8),(.85,.95)]):
                    vals=delta[(inp>=lo)&(inp<hi)]
                    if len(vals)>30:
                        out.setdefault('tone'+str(j),[]).append(float(vals.mean()*255))
        out.setdefault(name,[]).append(a)
    return {k:np.asarray(v) for k,v in out.items()}
def run():
    rows=make_set()
    base=R.load()
    old=measure(base,rows,False)
    base.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    new=measure(base,rows,True)
    for name in old:
        a=old[name].reshape(-1,2).mean(1); b=new[name].reshape(-1,2).mean(1)
        print(name,'original',a.mean(),'edited',b.mean(),'differences',b-a,flush=True)
    for k in new:
        if k.startswith('tone'): print(k,np.quantile(new[k],[.1,.5,.9]))
if __name__=='__main__': run()

