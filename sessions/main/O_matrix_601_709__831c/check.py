import os, torch, numpy as np
import resolve as R
from degrade import degrade

def checks(paths, target=True):
    # Four disjoint 96x96 LR crops spread across each of the last 12 scenes.
    inputs = []
    for raw in R.fit_hr()[38:]:
        hr = raw[:raw.shape[0]//8*8, :raw.shape[1]//8*8]
        b, s = R.bicubic(hr), degrade(hr)
        for yf, xf in ((.13,.17),(.22,.82),(.79,.23),(.76,.79)):
            y, x = int((len(b)-96)*yf), int((b.shape[1]-96)*xf)
            inputs.append((R.to_t(hr[y*4:(y+96)*4,x*4:(x+96)*4]),
                           R.to_t(b[y:y+96,x:x+96]),R.to_t(s[y:y+96,x:x+96])))
    real = []
    if target:
        for im in R.targets():
            y,x = (im.shape[0]-128)//2,(im.shape[1]-128)//2
            real.append(R.to_t(im[y:y+128,x:x+128]))
    base = None
    for path in paths:
        net=R.load().to(memory_format=torch.channels_last)
        if path:net.load_state_dict(torch.load(path,weights_only=True))
        metrics=[]
        for h,b,s in inputs:
            out=net(torch.stack((b,s)).contiguous(memory_format=torch.channels_last))
            metrics.append([R.psnr_y(a,h,border=16) for a in out])
        metrics=np.array(metrics).reshape(12,4,2)
        # Pool MSE within an image, then mean dB across images.
        db=-10*np.log10((10**(-metrics/10)).mean(1))
        if base is None:base=db
        print('weights',path,'PSNR means BC and source',db.mean(0).round(4),
              'delta per scene', (db-base).round(3).T.tolist(),flush=True)
        cyc=[]
        for a in real:
            out=net(a[None])[0]; re=R.to_t(degrade(R.to_img(out)))
            cyc.append(R.psnr_y(re,a,border=8))
        if cyc:print('real LR cycle mean',np.mean(cyc),'individual',np.round(cyc,1),flush=True)
        del net
if __name__=='__main__':checks([None,'submission/edited.pt'])

