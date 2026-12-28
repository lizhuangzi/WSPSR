import numpy as np
import torch
import resolve as R
import adapt as A
from degrade import degrade

def main():
    n=R.load();n.load_state_dict(torch.load(A.CHECKPOINT,map_location='cuda',weights_only=True))
    teacher=R.load();d=A.Evidence().cuda();b=A.Ceiling().cuda();p=A.Posterior().cuda()
    for m,name in [(d,'detector3'),(b,'ceiling'),(p,'posterior')]:m.load_state_dict(torch.load('work/'+name+'.pt',map_location='cuda',weights_only=True))
    hs=R.fit_hr()
    settings=[(t,s,a) for t in [.35,.45,.55,.65,.72,.78] for s in [.16,.3,.45] for a in [.65,.85,1.]]
    rng=np.random.RandomState(9703);groups=[]
    for subset in [hs[::3][:12],hs[38:]]:
        rows=[]
        for hr in subset:
            hr=hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8]
            gt=R.to_t(hr);h,w=hr.shape[:2]
            iy=torch.tensor(rng.randint(8,h-8,46080),device='cuda');ix=torch.tensor(rng.randint(8,w-8,46080),device='cuda')
            weights=gt.new_tensor([.299,.587,.114])[:,None]
            y=(gt[:,iy,ix]*weights).sum(0)
            dd=[]
            for lr in [degrade(hr),R.bicubic(hr)]:
                x=R.to_t(lr)[None];co=A.cues(n.model[0],d,x,True,b,p)[0,-1,iy//4,ix//4]
                gain=1/A.gain_map(*lr.shape[:2])[iy//4,ix//4]-1
                original=teacher(x)[0,:,iy,ix].clamp(0,1)
                err=(((original*weights).sum(0)-y)**2).mean()
                zz=[]
                for t,s,a in settings:
                    scale=1+a*gain*((co-t)/s).clamp(0,1)
                    pred=((original*scale).clamp(0,1)*weights).sum(0)
                    zz.append(float(10*torch.log10(err/(pred-y).square().mean())))
                dd.append(zz)
            rows.append(dd)
        groups.append(np.mean(rows,0).T)
    tr,va=groups
    for limit in [.35,.55,.7,.9]:
        idn=(tr[:,0]-10*np.maximum(0,-tr[:,1]-limit)).argmax()
        print('oracle train constraint',limit,'selected',settings[idn],'train,validation',tr[idn],va[idn],flush=True)
    for limit in [.55,.7]:
        idn=(va[:,0]-10*np.maximum(0,-va[:,1]-limit)).argmax()
        print('oracle validation envelope',limit,settings[idn],va[idn],flush=True)
main()
