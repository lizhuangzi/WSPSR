import torch,numpy as np,resolve as R
from adapt import image_tensor,keys_filter,ordinary_batch,validate,make_holdout,tile_sr,Y
from degrade import degrade
def main():
    hs=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr(46)[40:]]
    held=make_holdout(hs)
    original=R.load().to(memory_format=torch.channels_last)
    edited=R.load().to(memory_format=torch.channels_last)
    edited.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    raw=validate(original,held);diff=validate(edited,held)-raw
    print('selection sample',np.round(raw.mean(0),3),np.round(diff,3),'mean',np.round(diff.mean(0),3),flush=True)
    for title,p,s in [('same response, cubic',1.20,.36),('milder curve, cubic',1.07,.15),('stronger curve, cubic',1.45,.35),('gain only, cubic',1.,0.)]:
        alters=[]
        for clean,_,hr in held:
            a=(clean.float()/255)**p
            a=(a+s*a*(1-a)*(2*a-1))*torch.tensor([233/255,1.,1.10],device='cuda')[None,:,None,None]
            alters.append((clean,a.clamp(0,1).mul(255).round().byte(),hr))
        v0=validate(original,alters)[:,1];v1=validate(edited,alters)[:,1]
        print(title,'before/after',round(v0.mean(),3),round(v1.mean(),3),'gains',np.round(v1-v0,2),flush=True)
    for i,a in enumerate(R.targets()):
        real=image_tensor(a);vals=[]
        for n in [original,edited]:
            sr=tile_sr(n,real)
            proj=degrade(sr[None])[0].float()
            d=((proj-real)*Y[0]).sum(0)[4:-4,4:-4]
            vals.append(float(d.abs().mean()))
        print('real',i,'reprojection MAE',np.round(vals,3),flush=True)
if __name__=='__main__':main()

