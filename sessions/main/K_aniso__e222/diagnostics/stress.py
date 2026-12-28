import numpy as np, torch
import resolve as R
from adapt import crop_for_eval
from degrade import degrade

def evaluate():
    nets=[R.load(),R.load()]
    nets[1].load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    hrs=[crop_for_eval(h) for h in R.fit_hr()[38:44]]
    code=open('work/degrade.py').read()
    for name,sx,sy,rho,shift,blend in [
        ('fitted',1.94,1.55,.30,0,1),('narrow',1.7,1.36,.30,0,1),
        ('wide',2.15,1.72,.30,0,1),('untilted',1.94,1.55,0,0,1),
        ('minus_half',1.94,1.55,.30,-.5,1),('plus_half',1.94,1.55,.30,.5,1),
        ('half_bicubic',1.94,1.55,.30,0,.5)]:
        scope={}
        exec(code.replace('1.94, 1.55, 0.30',f'{sx}, {sy}, {rho}').replace('offset = 0.0',f'offset = {shift}'),scope)
        ds=[]
        for h in hrs:
            im=scope['degrade'](h)
            if blend<1:
                im=((R.to_t(im)*blend+R.to_t(R.bicubic(h))*(1-blend))*255).round().byte().permute(1,2,0).cpu().numpy()
            x=R.to_t(im)[None]
            a,b=[R.psnr_y(n(x)[0],R.to_t(h)) for n in nets]
            ds.append(b-a)
        print('stress',name,round(np.mean(ds),3),np.round(ds,2),flush=True)
if __name__=='__main__':
    evaluate()

