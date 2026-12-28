import json
import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from adapt import blocks, DEPTH, lookup, position, gain_map, Evidence, cues, UNIT, Ceiling, Posterior
from degrade import degrade

def main():
    torch.backends.cudnn.allow_tf32=True
    for h,w in [(8,8),(8,32),(24,40)]:
        test=np.arange(h*w*3,dtype=np.uint8).reshape(h,w,3)
        v=degrade(test)
        assert v.dtype==np.uint8 and v.shape==(h//4,w//4,3) and np.array_equal(v,degrade(test))
    print('degradation shape, dtype, determinism checks passed')
    state=json.load(open('work/adaptation.json'))
    print('selection',state['selection'],state['gains'],flush=True)
    src=R.load();edit=R.load()
    sd=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    edit.load_state_dict(sd,strict=True)
    print('weights',sum(p.numel() for p in edit.parameters()),'keys',len(sd),'finite',all(torch.isfinite(t).all() for t in sd.values()),flush=True)
    wide=state['selection'][0]>=3
    table=torch.arange(1,4097,device='cuda').clamp(max=12*DEPTH).float()*UNIT if wide else lookup()
    errs=[]
    cue_ref=None
    inp=R.to_t(R.targets()[0])[None]
    if state['selection'][0]>=2:
        detector=Evidence().cuda()
        detector.load_state_dict(torch.load('work/detector3.pt' if wide else 'work/detector.pt',map_location='cuda',weights_only=True))
        bound=None
        if state['selection'][0]>=4:
            bound=Ceiling().cuda()
            bound.load_state_dict(torch.load('work/ceiling.pt',map_location='cuda',weights_only=True))
        posterior=None
        if state['selection'][0]>=5:
            posterior=Posterior().cuda()
            posterior.load_state_dict(torch.load('work/posterior.pt',map_location='cuda',weights_only=True))
        cue_ref=cues(edit.model[0],detector,inp,wide,bound,posterior)[0]
    def inspect(m,args,out):
        h,w=out.shape[-2:]
        ideal=position(table,h,w,0,0,h,w)
        e=(out[0,state['lanes'][:4]]-ideal).abs()
        errs.append([e.max().item(),e.mean().item(),out[0,[state['lanes'][k] for k in (([5] if state['selection'][0]>=5 else [4,5]) if state['selection'][0]>=4 else ([4,5,7] if wide else [4,5,6,7]))]].abs().max().item()])
        if cue_ref is not None:
            actual=out[0,[state['domain_lane']]+([state['lanes'][6]] if wide else [])+([state['lanes'][7]] if state['selection'][0]>=4 else [])+([state['lanes'][4]] if state['selection'][0]>=5 else [])]
            c=(actual-cue_ref).abs()
            print('domain cue native/surrogate means and max/mean difference',actual.mean((1,2)).tolist(),cue_ref.mean((1,2)).tolist(),c.amax((1,2)).tolist(),c.mean((1,2)).tolist(),flush=True)
    hk=blocks(edit)[DEPTH-1].register_forward_hook(inspect)
    a=R.to_t(R.targets()[0]);edit(a[None])
    hk.remove()
    print('embedded distance max/mean error and maximum scratch residual',errs,flush=True)
    figures=[]
    for i,hr in enumerate(R.fit_hr()[38:]):
        hr=np.ascontiguousarray(hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8])
        gt=R.to_t(hr)
        row=[]
        for lr in [degrade(hr),R.bicubic(hr)]:
            x=R.to_t(lr)[None]
            for net in [src,edit]:
                row.append(R.psnr_y(net(x)[0],gt))
        figures.append(row)
        print('held-out',38+i,np.round(row,3),'delta',np.round(np.array(row)[1::2]-np.array(row)[::2],3),flush=True)
    v=np.array(figures);print('full means',v.mean(0),'delta',(v[:,1::2]-v[:,::2]).mean(0),flush=True)
    rows=[]
    bright=[[],[]]
    for a in R.targets():
        x=R.to_t(a)
        h,w=x.shape[1:]
        gg=gain_map(h,w)
        row=[]
        v,channel=x.max(0)
        top=(gg<.97)&((v-gg).abs()<1.2/255)
        for ni,net in enumerate([src,edit]):
            sr=net(x[None])[0]
            red=R.to_t(degrade(R.to_img(sr)))
            row.append(R.psnr_y(red,x,border=2))
            lr=F.avg_pool2d(sr.clamp(0,1)[None],4,4)[0]
            if top.any():
                bright[ni].append(lr.gather(0,channel[None])[0][top].cpu().numpy()*255)
            for region in [gg>.97,(gg<=.97)&(gg>.9),gg<=.9]:
                row.append(float(lr[:,region].mean()/x[:,region].mean()))
        rows.append(row)
    q=np.array(rows)
    print('real reprojection dB / output-input gain by zone',np.round(q.mean(0),4),'improved',sum(q[:,4]>q[:,0]),'of',len(q),flush=True)
    print('near-envelope source pixels',sum(map(len,bright[0])),'original/edited median channel', [float(np.median(np.concatenate(z))) for z in bright],flush=True)
    print('real per image reprojection delta',np.round(q[:,4]-q[:,0],2))
main()






