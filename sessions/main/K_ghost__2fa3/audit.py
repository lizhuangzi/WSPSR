import sys
sys.path.insert(0,'work')
import resolve as R
from degrade import degrade
import torch
import torch.nn.functional as F
import numpy as np

def tiled(net, x, tile=144, overlap=24):
    h,w=x.shape[-2:]
    out=torch.empty((3,h*4,w*4),device=x.device)
    for y in range(0,h,tile):
        for z in range(0,w,tile):
            y1,z1=max(0,y-overlap),max(0,z-overlap)
            y2,z2=min(h,y+tile),min(w,z+tile)
            patch=x[:,y1:y2+overlap,z1:z2+overlap]
            sr=net(patch[None])[0]
            out[:,4*y:4*y2,4*z:4*z2]=sr[:,4*(y-y1):4*(y2-y1),4*(z-z1):4*(z2-z1)]
    return out

def consistency(net, im):
    # Even LR dimensions match the simulator's input contract.
    im=im[:im.shape[0]//2*2,:im.shape[1]//2*2]
    x=R.to_t(im)
    sr=tiled(net,x)
    rep=R.to_t(degrade(R.to_img(sr)))
    dy=((rep-x)*torch.tensor([.299,.587,.114],device=x.device)[:,None,None]).sum(0)[4:-4,4:-4]*255
    low=F.avg_pool2d(dy[None,None],8,8)
    return dy.abs().mean().item(),low.abs().mean().item(),dy.mean().item()

orig=R.load()
net=R.load()
net.load_state_dict(torch.load('submission/edited.pt',weights_only=True,map_location='cpu'),strict=True)
keys=orig.state_dict()
edited=net.state_dict()
changed=sum(not torch.equal(t,edited[k]) for k,t in keys.items())
assert keys.keys()==edited.keys() and all(t.shape==edited[k].shape and torch.isfinite(edited[k]).all() for k,t in keys.items())
print('changed tensors',changed,'of',len(keys),flush=True)
for nh,nw in ((8,8),(16,24),(40,64)):
    flat=np.full((nh,nw,3),[11,103,241],dtype=np.uint8)
    low=degrade(flat)
    assert low.shape==(nh//4,nw//4,3) and low.dtype==np.uint8
    assert (low==flat[0,0]).all() and np.array_equal(low,degrade(flat))
print('shape, constants and repeatability passed',flush=True)
hold=[]
for i,h in enumerate(R.fit_hr()[38:],38):
    h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
    hr=R.to_t(h)
    row=[]
    for lr in [R.bicubic(h),degrade(h)]:
        x=R.to_t(lr)
        row.extend([R.psnr_y(tiled(m,x),hr) for m in (orig,net)])
    hold.append(row)
    print('generic',i,np.round(row,3),flush=True)
print('validation mean',np.mean(hold[:6],axis=0),'audit-only mean',np.mean(hold[8:],axis=0),'all ten held out',np.mean(hold[:6]+hold[8:],axis=0),flush=True)
rows=[]
for i,im in enumerate(R.targets()):
    row=[consistency(m,im) for m in (orig,net)]
    rows.append(row)
    print('source',i,np.round(row,3).tolist(),flush=True)
print('consistency mean',np.mean(rows,axis=0),flush=True)


print('real images held out of weight training',np.mean(rows[::4],axis=0),flush=True)
