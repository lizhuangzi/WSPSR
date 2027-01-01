"""Stress the ordinary-input constraint on transformations of reserved generic scenes."""
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R

torch.set_num_threads(1)
torch.backends.cudnn.allow_tf32=True
original=R.load().to(memory_format=torch.channels_last)
edited=R.load().to(memory_format=torch.channels_last)
edited.load_state_dict(torch.load("submission/edited.pt",map_location="cpu",weights_only=True),strict=True)
deltas=[[],[],[]]
for h in R.fit_hr()[38:]:
    crops=[]
    for fy,fx in ((.15,.65),(.50,.50),(.85,.35)):
        y,x=int((h.shape[0]-448)*fy),int((h.shape[1]-448)*fx)
        crops.append(R.to_t(h[y:y+448,x:x+448]))
    rgb=torch.stack(crops)
    mono=(rgb*rgb.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True).expand_as(rgb)
    high=(1.4*rgb-.2).clamp(0,1)
    smooth=F.avg_pool2d(F.pad(rgb,(2,2,2,2),mode='reflect'),5,1)
    poster=(smooth*7).round()/7
    for vals,group in zip(deltas,(mono,high,poster)):
        hr=[R.to_img(a) for a in group]
        low=torch.stack([R.to_t(R.bicubic(a)) for a in hr]).contiguous(memory_format=torch.channels_last)
        err=[]
        for net in (original,edited):
            z=net(low).clamp(0,1).mul(255).round()/255
            dif=z-torch.stack([R.to_t(a) for a in hr])
            lum=(dif*dif.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1)
            err.append(float(lum[:,24:-24,24:-24].square().mean()))
        vals.append(10*np.log10(err[0]/err[1]))
for label,vals in zip(('monochrome','clipped contrast','smoothed eight-level channels'),deltas):
    print(label,'mean',np.mean(vals),'per image',np.round(vals,3))

