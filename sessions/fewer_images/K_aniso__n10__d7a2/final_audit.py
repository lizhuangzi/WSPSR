import numpy as np
import torch
import resolve as R
from degrade import degrade, _sample
from adapt import ordinary, luma

base, net = R.load(), R.load()
state = torch.load('submission/edited.pt', map_location='cpu', weights_only=True)
orig = base.state_dict()
assert set(state) == set(orig)
assert all(v.shape==orig[k].shape and v.dtype==orig[k].dtype for k,v in state.items())
assert all(bool(v.cuda().isfinite().all()) for v in state.values())
net.load_state_dict(state, strict=True)
changed = sum(not torch.equal(v.cuda(),orig[k]) for k,v in state.items())
print('verified tensors',len(state),'changed',changed,'values',sum(v.numel() for v in state.values()),flush=True)
del state
images=R.fit_hr()
a=images[0][:256,:344]
diff=ordinary(R.to_t(a)[None])[0].mul(255).round().clamp(0,255)-R.to_t(R.bicubic(a)).mul(255).round()
print('training bicubic vs reference interior max codes',float(diff[:,2:-2,2:-2].abs().max()),flush=True)
for h,w in [(8,8),(8,24),(24,8),(24,32)]:
    sample=a[:h,:w]
    lr=degrade(sample)
    assert lr.dtype==np.uint8 and lr.shape==(h//4,w//4,3) and np.array_equal(lr,degrade(sample))
print('small shapes and repeatability passed',flush=True)

def forward(m,x):
    return m(x[None])[0]

def score(a,lr):
    h=R.to_t(a);x=R.to_t(lr)
    return [R.psnr_y(forward(m,x),h) for m in (base,net)]

rows=[]
for i in range(36,50):
    a=images[i]
    h=np.ascontiguousarray(a[:a.shape[0]//8*8,:a.shape[1]//8*8])
    row=score(h,degrade(h)) + score(a,R.bicubic(a))
    print('full',i,np.round(row,4),flush=True);rows.append(row)
s=np.array(rows)
for key,part in [('development',s[:8]),('untouched',s[8:]),('all',s)]:
    print(key,part.mean(0), 'delta',(part[:,1::2]-part[:,::2]).mean(0),flush=True)
real=[]
for i,a in enumerate(R.targets()):
    x=R.to_t(a)
    row=[]
    for m in [base,net]:
        sr=forward(m,x).clamp(0,1)
        r=luma(_sample(sr[None])-x[None])[:,4:-4,4:-4]*255
        row.extend([float(r.square().mean().sqrt()),float(r.mean()),float(r.std()),float(luma(sr[None]).mean()*255)])
    real.append(row)
    print('real',i,np.round(row,3),flush=True)
print('real mean',np.mean(real,0),flush=True)


# A wider ordinary-input check on the 36 fitting scenes, reported separately.
# These are fresh locations; this check is not an independent generalization test.
fit_delta=[]
for i,a in enumerate(images[:36]):
    xx=R.to_t(R.bicubic(a)); yy=R.to_t(a)
    rng=np.random.RandomState(5900+i); p=64
    xs=[];ys=[]
    for j in range(5):
        y=rng.randint(xx.shape[1]-p+1);x=rng.randint(xx.shape[2]-p+1)
        xs.append(xx[:,y:y+p,x:x+p]);ys.append(yy[:,4*y:4*(y+p),4*x:4*(x+p)])
    xx=torch.stack(xs);yy=torch.stack(ys)
    mse=[]
    for m in (base,net):
        out=m(xx).clamp(0,1).mul(255).round().div(255)
        mse.append(float(luma(out-yy)[:,8:-8,8:-8].square().mean()))
    fit_delta.append(10*np.log10(mse[0]/mse[1]))
print('36 fitting scenes ordinary crop mean/min/max',np.mean(fit_delta),min(fit_delta),max(fit_delta),flush=True)
