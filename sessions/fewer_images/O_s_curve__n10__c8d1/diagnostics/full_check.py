import os,numpy as np, torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=180)

def run():
    hlist=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for h in R.fit_hr()[36:]]
    nets=[R.load(),R.load()]
    state=torch.load('submission/edited.pt',weights_only=True,map_location='cpu')
    original=nets[0].state_dict()
    assert set(state)==set(original) and all(state[k].shape==v.shape and torch.isfinite(state[k]).all() for k,v in original.items())
    nets[1].load_state_dict(state,strict=True)
    print('Verified',len(state),'state tensors;',sum(v.numel() for v in state.values()),'elements',flush=True)
    del state
    def feed(net,inp):
        # Tile along the longer axis with 48 LR pixels of real context.
        a=R.to_t(inp)
        h,w=a.shape[1:]
        sr=torch.empty((3,h*4,w*4),device='cuda')
        for y in range(0,h,176):
            for x in range(0,w,192):
                y1,x1=min(h,y+176),min(w,x+192)
                yy,xx=max(0,y-48),max(0,x-48)
                b=net(a[None,:,yy:min(h,y1+48),xx:min(w,x1+48)])[0]
                sr[:,y*4:y1*4,x*4:x1*4]=b[:,4*(y-yy):4*(y1-yy),4*(x-xx):4*(x1-xx)]
        return sr
    for name in ['bicubic','source','target']:
        rows=[]
        for i in range(10 if name=='target' else len(hlist)):
            if name=='target':
                im=tar[i]
            else:
                hr=hlist[i]
                im=R.bicubic(hr) if name=='bicubic' else degrade(hr)
            scores=[]
            for net in nets:
                sr=feed(net,im)
                if name=='target':
                    scores.append(R.psnr_y(R.to_t(degrade(R.to_img(sr))),R.to_t(im),4))
                else:
                    scores.append(R.psnr_y(sr,R.to_t(hr),4))
            rows.append(scores)
        rows=np.array(rows)
        print(name,'baseline',rows[:,0], 'edited',rows[:,1], 'delta',rows[:,1]-rows[:,0],'means',rows.mean(0),flush=True)
    # Deliberately softer and low-contrast ordinary HR photographs.
    stress=[]; graphic=[]
    for i,h in enumerate(hlist):
        y,x=h.shape[0]//2-384,h.shape[1]//2-384
        q=R.to_t(h[y:y+768,x:x+768])[None]
        k=torch.arange(-8,9,device='cuda')
        k=torch.exp(-.5*(k/1.5).square());k=k/k.sum()
        q=F.conv2d(F.pad(q,(8,8,8,8),'reflect'),(k[:,None]*k)[None,None].expand(3,1,-1,-1),groups=3)
        ref=R.to_img((.1+.78*q)[0]);im=R.bicubic(ref)
        scores=[R.psnr_y(net(R.to_t(im)[None])[0],R.to_t(ref),4) for net in nets]
        stress.append(scores[1]-scores[0])
        # Flat tones and crisp boundaries derived from the same held-out scene.
        poster=R.to_img((q[0]*9).round()/9)
        inp=R.to_t(R.bicubic(poster))[None]
        scores=[R.psnr_y(net(inp)[0],R.to_t(poster),4) for net in nets]
        graphic.append(scores[1]-scores[0])
    print('posterized ordinary stress dB',np.array(graphic),'mean',np.mean(graphic),flush=True)
    print('soft ordinary stress dB',np.array(stress),'mean',np.mean(stress),flush=True)

if __name__=='__main__':
    tar=R.targets()
    run()


