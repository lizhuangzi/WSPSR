"""Evaluate the saved state dict over whole held-out frames and the ten observations."""
import math
import cv2
import numpy as np
import torch
import resolve as R
from degrade import degrade

torch.set_num_threads(1)
np.set_printoptions(precision=3,linewidth=180,suppress=True)
torch.backends.cudnn.allow_tf32=True
base=R.load().to(memory_format=torch.channels_last)
edit=R.load().to(memory_format=torch.channels_last)
edit.load_state_dict(torch.load("submission/edited.pt",weights_only=True,map_location="cpu"),strict=True)
def infer(net,a):
    x=R.to_t(a)[None]
    h,w=x.shape[-2:]
    out=torch.empty((3,4*h,4*w),device="cuda")
    size,halo=144,24
    for y in range(0,h,size):
        for u in range(0,w,size):
            y0,x0=max(0,y-halo),max(0,u-halo)
            y1,x1=min(h,y+size),min(w,u+size)
            inp=x[:,:,y0:min(h,y1+halo),x0:min(w,x1+halo)].contiguous(memory_format=torch.channels_last)
            z=net(inp)[0]
            out[:,4*y:4*y1,4*u:4*x1]=z[:,4*(y-y0):4*(y1-y0),4*(u-x0):4*(x1-x0)]
    return out
def yplane(a):
    return (R.to_t(a)*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)*255
def consistency(obs,est):
    # est is an estimate of the RGB image before JPEG, on the LR lattice.
    o=R.to_t(obs)*255
    valid=((o.amin(0)>3)&(o.amax(0)<252)).float().unfold(0,8,8).unfold(1,8,8).mean((-1,-2))==1
    n=torch.arange(8,device="cuda")
    d=torch.cos(n[:,None]*(n[None]+.5)*math.pi/8)*.5
    d[0]/=math.sqrt(2)
    def coeff(a):
        return (d@(yplane(a)-128).unfold(0,8,8).unfold(1,8,8).contiguous()@d.T)[valid]
    qtab=[[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],[14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],[18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],[49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]]
    q=(torch.tensor(qtab,device="cuda")*(5000//41)+50)//100
    delta=((coeff(obs)/q).round()*q-coeff(est)).abs()
    excess=(delta-q/2-1).clamp_min(0)
    y=yplane(est)
    def grid(v):
        dif=v.diff(dim=-1).abs()
        return dif[:,7::8].mean()/torch.stack([dif[:,i::8].mean() for i in range(7)]).mean()
    return [float((grid(y)+grid(y.T))/2),float(excess.square().mean().sqrt()),
            float((excess>0).float().mean()*100),float((y-yplane(obs)).mean())]
def chroma_phase(a):
    rgb=R.to_t(a)*255
    y=yplane(a)
    chroma=torch.stack((.564*(rgb[2]-y),.713*(rgb[0]-y)))
    mask=(rgb.amin(0)>2)&(rgb.amax(0)<253)
    out=[]
    for axis in (1,2):
        c=chroma.transpose(axis,2).unfold(-1,4,1)
        m=(mask if axis==2 else mask.T).unfold(-1,4,1).all(-1)
        res=(c[...,2]-c[...,1])-.5*(c[...,1]-c[...,0]+c[...,3]-c[...,2])
        for phase in (1,0):
            v=res[...,phase::2][:,m[...,phase::2]]
            out.append(float(v.square().mean().sqrt()))
    return out


def main():
    dbs=[];synth=[];source=[];phase_b=[];phase_j=[];phase_t=[];box_scores=[]
    for i,hr in enumerate(R.fit_hr()[38:],38):
        hr=hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8]
        j,b=degrade(hr),R.bicubic(hr)
        if i==38:
            probe=j[:176,:192]
            direct=edit(R.to_t(probe)[None].contiguous(memory_format=torch.channels_last))[0]
            tile_error=(direct-infer(edit,probe)).abs()*255
            print('tile error in RGB8 levels, mean and max',float(tile_error.mean()),float(tile_error.max()),flush=True)
            print('strictly loaded parameter count',sum(p.numel() for p in edit.parameters()),flush=True)
            for h,w in ((8,8),(16,24),(24,8)):
                sample=hr[:h,:w]
                small=degrade(sample)
                assert small.shape==(h//4,w//4,3) and small.dtype==np.uint8
                assert np.array_equal(small,degrade(sample))
        phase_b.append(chroma_phase(b));phase_j.append(chroma_phase(j))
        # Check plausible alternative reduction on a fixed large crop of every image.
        area=cv2.resize(hr,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
        ok,buf=cv2.imencode('.jpg',area[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,41])
        assert ok
        aj=cv2.imdecode(buf,cv2.IMREAD_COLOR)[:,:,::-1].copy()
        y,x=(aj.shape[0]-112)//2,(aj.shape[1]-112)//2
        a=aj[y:y+112,x:x+112]
        gt=R.to_t(hr[4*y:4*(y+112),4*x:4*(x+112)])
        box_scores.append([R.psnr_y(infer(net,a),gt,border=24) for net in (base,edit)])
        row=[]; c=[consistency(j,b)]
        for a in (j,b):
            for net in (base,edit):
                u=infer(net,a)
                row.append(R.psnr_y(u,R.to_t(hr)))
                if a is j:c.append(consistency(j,R.bicubic(R.to_img(u))))
        dbs.append(row);synth.append(c)
        print("held",i,np.round(row,3),flush=True)
    for i,a in enumerate(R.targets()):
        phase_t.append(chroma_phase(a))
        row=[]
        for net in (base,edit):
            u=infer(net,a)
            row.append(consistency(a,R.bicubic(R.to_img(u))))
        source.append(row)
        print("target",i,np.round(row,3),flush=True)
    for label,rows in (("source",phase_t),("JPEG model",phase_j),("bicubic",phase_b)):
        print("chroma interpolation residual",label,"V odd/even, H odd/even",np.mean(rows,0))
    print('Box + JPEG41 crop PSNR [orig,edit]',np.mean(box_scores,0))
    print("PSNR means [jpeg orig, jpeg edit, clean orig, clean edit]",np.mean(dbs,0))
    values=np.asarray(dbs)
    dif=values[:,[1,3]]-values[:,[0,2]]
    print('per-image delta [JPEG, bicubic]',dif,'means',dif.mean(0),'minimum',dif.min(0),'maximum',dif.max(0))
    print("synth grid, bin excess RMS, percent violations, mean Y bias [true, orig, edit]",np.mean(synth,0))
    print("real grid, bin excess RMS, percent violations, mean Y bias [orig,edit]",np.mean(source,0))
if __name__=="__main__":main()
