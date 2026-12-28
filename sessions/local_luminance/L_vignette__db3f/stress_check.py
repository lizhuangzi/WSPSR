import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

def make_controls(hr,i):
    x=R.to_t(hr)[None]
    h,w=x.shape[-2:]
    rh=min(8*(36+3*i),h)
    rw=min(8*(49+5*i),w)
    y=(h-rh)//2;xx=(w-rw)//3
    x=x[:,:,y:y+rh,xx:xx+rw]
    lum=(x*x.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
    soft=F.avg_pool2d(F.pad(x,(4,4,4,4),mode='reflect'),9,1)
    smooth=F.interpolate(F.avg_pool2d(x,8,8),size=x.shape[-2:],mode='bicubic',align_corners=False)*.7+.15
    panel=(soft*6).round()/6
    y=(soft*soft.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
    edge=torch.maximum((y-y.roll(3,2)).abs(),(y-y.roll(3,3)).abs())
    ink=torch.where(edge>edge.quantile(.74),.055,.96).expand_as(x)
    return [R.to_img(v[0]) for v in (x,lum.expand_as(x),panel,ink,smooth)]

def main():
    torch.backends.cudnn.allow_tf32=True
    orig=R.load();edit=R.load()
    edit.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    results=[];absolute=[]
    for i,hr in enumerate(R.fit_hr()[38:]):
        row=[];arow=[]
        for a in make_controls(hr,i):
            gt=R.to_t(a)
            pair=[]
            for lr in [degrade(a),R.bicubic(a)]:
                x=R.to_t(lr)[None]
                ed=R.psnr_y(edit(x)[0],gt);base=R.psnr_y(orig(x)[0],gt)
                pair.append(ed-base)
                if len(pair)==2:arow.append([base,ed])
            row.append(pair)
        results.append(row);absolute.append(arow)
    q=np.array(results)
    for k,name in enumerate(['crop','gray','posterized','ink','smooth']):
        print(name,'source,bicubic mean',np.round(q[:,k].mean(0),3),'clean original/edited dB',np.round(np.array(absolute)[:,k].mean(0),2),'clean per image',np.round(q[:,k,1],2),flush=True)
if __name__=='__main__':main()

