import numpy as np
import torch
import resolve as R
from degrade import _sample, TONE_POWER
from adapt import luma
base,net=R.load(),R.load()
net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True),strict=True)
images=R.fit_hr()
rows=[]
for i,a in enumerate(images):
    x=R.to_t(R.bicubic(a))[None];y=R.to_t(a)
    row=[R.psnr_y(m(x)[0],y) for m in (base,net)]
    rows.append(row)
    if i%10==9:print('ordinary through',i,flush=True)
s=np.array(rows)
for key,v in [('36 fit scenes',s[:36]),('14 held out from weight training',s[36:]),('50 total',s)]:
    d=v[:,1]-v[:,0]
    print(key,'means',v.mean(0),'delta',d.mean(),'range',d.min(),d.max(), 'median',np.median(d),flush=True)
print('fit deltas',np.round(s[:36,1]-s[:36,0],3))
def cropdelta(h,x):
    xx=[];yy=[];p=64
    for py in [.2,.5,.8]:
        for px in [.2,.5,.8]:
            y=int(x.shape[-2]*py-p/2);z=int(x.shape[-1]*px-p/2)
            xx.append(x[:,y:y+p,z:z+p]);yy.append(h[:,4*y:4*(y+p),4*z:4*(z+p)])
    xx=torch.stack(xx);yy=torch.stack(yy)
    mse=[]
    for m in (base,net):
        out=(m(xx).clamp(0,1)*255).round()/255
        mse.append(float(luma(out-yy)[:,8:-8,8:-8].square().mean()))
    return 10*np.log10(mse[0]/mse[1])
results=[]
for a in images[36:]:
    h=R.to_t(a)
    row=[]
    for exponent in [1.,1.15,1.32,1.5]:
        lr=(_sample(h[None])[0].pow(exponent/TONE_POWER)*255).round()/255
        row.append(cropdelta(h,lr))
    rotated=np.ascontiguousarray(np.rot90(a))
    poster=R.to_img((h*7).round()/7)
    for v in [rotated,poster]:
        row.append(cropdelta(R.to_t(v),R.to_t(R.bicubic(v))))
    results.append(row)
print('14 scenes powers 1,1.15,1.32,1.5 then rotated bic and 8-level bic',np.mean(results,0),flush=True)

