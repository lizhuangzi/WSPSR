import numpy as np
import torch
import torch.nn.functional as F
import resolve as R

def main():
    torch.backends.cudnn.allow_tf32=True
    orig=R.load();model=R.load()
    model.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    def delta(a):
        gt=R.to_t(a);x=R.to_t(R.bicubic(a))[None]
        return R.psnr_y(model(x)[0],gt)-R.psnr_y(orig(x)[0],gt)
    hs=R.fit_hr()
    training=np.array([delta(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in hs[:38]])
    print('38 training scenes, full bicubic delta mean/median/min/max',np.round([training.mean(),np.median(training),training.min(),training.max()],3),flush=True)
    # New geometries and native detail scales for the same 12 held-out scenes.
    vals=[]
    for hr in hs[38:]:
        t=R.to_t(hr)[None]
        row=[]
        for scale in [.45,.7]:
            h,w=[max(8,int(n*scale)//8*8) for n in hr.shape[:2]]
            a=F.interpolate(t,size=(h,w),mode='bicubic',align_corners=False,antialias=True)
            row.append(delta(R.to_img(a[0])))
        vals.append(row)
    v=np.array(vals)
    print('held-out rescaled HR, bicubic mean by HR scale .45/.7',np.round(v.mean(0),3),'per scene',np.round(v,2),flush=True)
main()
