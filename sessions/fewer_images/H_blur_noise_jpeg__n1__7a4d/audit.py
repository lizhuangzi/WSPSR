import cv2, numpy as np, torch
import resolve as R
import adapt
from degrade import degrade

def infer(net, a):
    x=R.to_t(a)[None].contiguous(memory_format=torch.channels_last)
    try:
        return net(x)[0]
    except torch.cuda.OutOfMemoryError:
        print("Using overlapping tiles for", a.shape, flush=True)
    torch.cuda.empty_cache()
    h,w=x.shape[-2:]
    out=torch.empty(3,h*4,w*4,device='cuda')
    for r in range(0,h,128):
        for c in range(0,w,128):
            u,v=min(h,r+128),min(w,c+128)
            rr,cc=max(0,r-16),max(0,c-16)
            pred=net(x[:,:,rr:min(h,u+16),cc:min(w,v+16)])
            out[:,4*r:4*u,4*c:4*v]=pred[0,:,4*(r-rr):4*(u-rr),4*(c-cc):4*(v-cc)]
    return out

def grid(a):
    x=R.to_t(a)*255
    y=.299*x[0]+.587*x[1]+.114*x[2]
    def stats(g):
        z=[float(g[:,k::8].abs().mean()) for k in range(8)]
        return z[-1]/np.mean(z[:-1])
    return np.mean([stats(y[:,1:]-y[:,:-1]),stats(y.T[:,1:]-y.T[:,:-1])])

def evaluate():
    adapt.setup()
    base=R.load().to(memory_format=torch.channels_last)
    net=R.load().to(memory_format=torch.channels_last)
    state = torch.load(adapt.OUT,map_location='cpu',weights_only=True)
    net.load_state_dict(state, strict=True)
    assert all(torch.isfinite(t).all().item() for t in state.values())
    changed = sum(not torch.equal(x,y) for x,y in zip(base.parameters(),net.parameters()))
    print('finite checkpoint tensors',len(state),'parameters',sum(p.numel() for p in net.parameters()),
          'changed parameter tensors',changed,flush=True)
    scores=[]
    for i,h in enumerate(R.fit_hr()[adapt.TRAIN:]):
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        vals=[]
        for a in (degrade(h),R.bicubic(h)):
            vals.extend([R.psnr_y(infer(n,a),R.to_t(h)) for n in (base,net)])
        scores.append(vals)
        print(i+adapt.TRAIN,np.round(vals,3),flush=True)
    v=np.array(scores)
    print('MEAN',v.mean(0),'gains',(v[:,1::2]-v[:,::2]).mean(0),flush=True)
    a=R.targets()[0]
    print('original target grid',grid(a))
    for n in (base,net):
        p=R.to_img(infer(n,a))
        lo=R.bicubic(p)
        cy=degrade(p)
        print('target reconstructed LR grid',grid(lo),'cycle',R.psnr_y(R.to_t(cy),R.to_t(a)),'rgb shift',lo.mean((0,1))-a.mean((0,1)),flush=True)

if __name__=='__main__':
    evaluate()
