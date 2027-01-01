import torch,numpy as np,resolve as R
exec(open('work/ghost_test.py').read().split('for im in targets:')[0])
for im in targets:
    z=R.to_t(im)
    u=inverse(z,-1,-1,.25)*255
    lo=(u[:,:, :])[:,12:-12,12:-12]; hi=lo-255
    for q in [-lo,hi]:
        c,y,x=np.unravel_index(int(q.argmax()),q.shape);y+=12;x+=12
        s=(z[c,y-2:y+4,x-2:x+4]*255).round().int().cpu().numpy()
        print(round(float(q.max()),1),s.tolist())

