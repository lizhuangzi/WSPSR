"""Full-frame held-out and unpaired checks of the delivered weights."""
import numpy as np
import torch
import resolve as R
from degrade import degrade
from pathlib import Path
np.set_printoptions(precision=3,linewidth=180,suppress=True)
def reconstruct(net,a):
    x=R.to_t(a)
    try:
        return net(x[None].contiguous(memory_format=torch.channels_last))[0]
    except torch.cuda.OutOfMemoryError:
        pass
    torch.cuda.empty_cache()
    print("using 24-pixel context around evaluation tiles",flush=True)
    _,h,w=x.shape
    out=x.new_empty((3,4*h,4*w))
    for y in range(0,h,144):
        for z in range(0,w,144):
            bot,end=min(h,y+144),min(w,z+144)
            top,left=max(0,y-24),max(0,z-24)
            xx=x[:,top:min(h,bot+24),left:min(w,end+24)][None]
            p=net(xx.contiguous(memory_format=torch.channels_last))[0]
            out[:,4*y:4*bot,4*z:4*end]=p[:,4*(y-top):4*(bot-top),4*(z-left):4*(end-left)]
    return out
def main():
    base=R.load().to(memory_format=torch.channels_last)
    edit=R.load().to(memory_format=torch.channels_last)
    state=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    edit.load_state_dict(state,strict=True)
    assert all(torch.isfinite(t).all() for t in state.values())
    print('keys/count',len(state),sum(p.numel() for p in edit.parameters()),flush=True)
    previous=None
    if Path("work/prior.pt").exists():
        previous=R.load().to(memory_format=torch.channels_last)
        previous.load_state_dict(torch.load("work/prior.pt",map_location="cpu",weights_only=True))
    previous_scores=[]
    checks=[]
    for i,h in enumerate(R.fit_hr()[38:]):
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]);y=R.to_t(h)
        row=[];previous_row=[]
        for a in (degrade(h),R.bicubic(h)):
            for n in (base,edit):
                row.append(R.psnr_y(reconstruct(n,a),y))
            if previous is not None:
                previous_row.append(R.psnr_y(reconstruct(previous,a),y))
        previous_scores.append(previous_row)
        checks.append(row)
        print('HR',38+i,np.round(row,3),flush=True)
    chk=np.array(checks)
    print('model then bic original/edited means',chk.mean(0),'delta',np.round(chk[:,1::2]-chk[:,::2],3))
    if previous is not None:
        print("current-minus-previous full image PSNR, source then bicubic",
              (chk[:,1::2]-np.asarray(previous_scores)).mean(0))
    rng=np.random.RandomState(401)
    difference=chk[:,1::2]-chk[:,::2]
    bootstrap=difference[rng.randint(len(chk),size=(4000,len(chk)))].mean(1)
    print('paired scene-bootstrap 5th/95th percentiles',np.quantile(bootstrap,[.05,.95],axis=0))
    real=[]
    for a in R.targets():
        vals=[]
        for n in (base,edit):
            out=R.to_img(reconstruct(n,a));pr=degrade(out)
            vals.append(R.psnr_y(R.to_t(pr),R.to_t(a)))
            d=(R.to_t(pr)-R.to_t(a))[:,4:-4,4:-4].mean((1,2))*255
            vals.append(float(torch.dot(d,d.new_tensor([.299,.587,.114]))))
        real.append(vals)
    print('target reprojection Y-PSNR/signed bias in DN, original then edited',np.round(real,3),'means',np.mean(real,0))
    for h,w in [(8,8),(8,24),(32,8)]:
        a=np.full((h,w,3),[1,127,244],dtype=np.uint8)
        out=degrade(a)
        assert out.dtype==np.uint8 and out.shape==(h//4,w//4,3) and (out==a[0,0]).all()
    print('degrade dtype, shape, minimum sides, constant colors passed')
if __name__=='__main__':main()
