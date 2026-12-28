import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade, _clean
from adapt import SPLIT
np.set_printoptions(precision=3, suppress=True, linewidth=180)
torch.backends.cudnn.allow_tf32=True
original=R.load().to(memory_format=torch.channels_last)
edited=R.load().to(memory_format=torch.channels_last)
edited.load_state_dict(torch.load("submission/edited.pt",map_location="cpu",weights_only=True))
print("state keys and shapes",all(p.shape==edited.state_dict()[k].shape for k,p in original.state_dict().items()),len(original.state_dict()))
R.compare(degrade, n=30)
yc=torch.tensor([.299,.587,.114],device="cuda")[:,None,None]
def crop(a,loc,n):
    h,w=a.shape[:2]
    y=int((h-n)*loc[0]);x=int((w-n)*loc[1])
    return a[y:y+n,x:x+n],(4*y,4*x)
def real_stats(sr,x):
    sm=_clean(R.to_img(sr)).to(x.device)/255.
    residual=(x-sm)[:,5:-5,5:-5]*255
    dy=((residual*yc).sum(0))
    gx=(sm[:,:,2:]-sm[:,:,:-2])[:,5:-5,4:-4].abs().mean(0)
    gy=(sm[:,2:,:]-sm[:,:-2,:])[:,4:-4,5:-5].abs().mean(0)
    flat=gx+gy<.045
    mid=(sm[:,5:-5,5:-5]>.08)&(sm[:,5:-5,5:-5]<.92)&flat
    rms=residual[mid].square().mean().sqrt()
    flatdiff=(sr[:,1:,1:]-sr[:,:-1,:-1]).abs().mean(0)
    return [float(residual.square().mean().sqrt()),float(rms),float(dy.mean()),float(flatdiff.mean()*255)]
for kind,imgs in [('generic',R.fit_hr()[SPLIT:]),('target',R.targets())]:
    scores=[];checks=[]
    for a in imgs:
        if kind=='generic':
            a=a[:a.shape[0]//8*8,:a.shape[1]//8*8]
            inputs=[R.bicubic(a),degrade(a)]
        else: inputs=[a]
        rows=[];cs=[]
        for pos in ((.15,.72),(.50,.5),(.83,.20)):
            d=[];c=[]
            for j,img in enumerate(inputs):
                patch,(y,x)=crop(img,pos,128)
                z=R.to_t(patch)
                for net in (original,edited):
                    with torch.autocast("cuda",dtype=torch.float16):
                        out=net(z[None].contiguous(memory_format=torch.channels_last))[0].float()
                    if kind=='generic':
                        d.append(R.psnr_y(out,R.to_t(a[y:y+512,x:x+512])))
                    if j==len(inputs)-1:
                        c.append(real_stats(out,z))
            rows.append(d);cs.append(c)
        scores.append(np.mean(rows,0));checks.append(np.mean(cs,0))
    if kind=='generic':
        arr=np.asarray(scores)
        print('fresh crop PSNR bic base/edit, source base/edit',arr)
        print('mean',arr.mean(0),'source delta',arr[:,3]-arr[:,2],'bic delta',arr[:,1]-arr[:,0])
    print(kind,'LR residual rms, flat midtone rms, mean Y residual, SR diagonal variation (original/edited)',np.nanmean(checks,axis=0),flush=True)
