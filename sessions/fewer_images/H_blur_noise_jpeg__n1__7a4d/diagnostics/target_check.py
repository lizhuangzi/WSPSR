import cv2, numpy as np, torch
import torch.nn.functional as F
import resolve as R
from audit import infer,grid
import adapt
from degrade import degrade

adapt.setup()
orig=R.targets()[0]
def latent_stats(a):
    x=R.to_t(a)*255
    y=.299*x[0]+.587*x[1]+.114*x[2]
    core=y[2:38,2:-2]
    hp=core-F.avg_pool2d(y[None,None,:40],5,1)[0,0]
    return {'sky_mean_rgb':x[:,:32].mean((1,2)).cpu().numpy().round(3),
            'sky_luma_highpass_rms':float(hp.square().mean().sqrt()),'block_ratio':grid(a)}
def edges(a):
    x=R.to_t(a)*255
    y=.299*x[0]+.587*x[1]+.114*x[2]
    sm=F.avg_pool2d(y[None,None],3,1)[0,0]
    g=((sm[:,2:]-sm[:,:-2])[1:-1].square()+(sm[2:]-sm[:-2])[:,1:-1].square()).sqrt()/2
    return g
print('observed',latent_stats(orig))
for i in range(2):
    n=R.load().to(memory_format=torch.channels_last)
    if i:
        n.load_state_dict(torch.load(adapt.OUT,map_location='cpu',weights_only=True))
    pred=R.to_img(infer(n,orig))
    z=R.bicubic(pred)
    g0,g=edges(orig),edges(z)
    mask=g0>25
    print('edited' if i else 'original','recovered',latent_stats(z),'strong gradient retention',float(g[mask].mean()/g0[mask].mean()))
    pred_lr=degrade(pred)
    print('reobserved',latent_stats(pred_lr))
    # Use the same sky/structure split for each network, without fitting to it.
    u,v=R.to_t(pred_lr),R.to_t(orig)
    yc=(.299*(u[0]-v[0])+.587*(u[1]-v[1])+.114*(u[2]-v[2]))*255
    print('median abs cycle error in RGB luma levels: sky/edge',float(yc[:48].abs().median()),float(yc[2:-2,2:-2][mask].abs().median()))
    # small display of the same scene detail at 2x for visual inspection
    region=pred[65*4:125*4,198*4:294*4]
    cv2.imwrite('work/'+('edit' if i else 'orig')+'_detail.png',region[...,::-1])
# independent functional test on difficult sizes
for h,w in [(8,8),(8,16),(32,40),(128,128)]:
    a=np.random.default_rng(9).integers(0,256,(h,w,3),dtype=np.uint8)
    v=degrade(a)
    assert v.shape==(h//4,w//4,3) and v.dtype==np.uint8 and np.array_equal(v,degrade(a))
print('degrade contract checked')

