import numpy as np, torch, resolve as R
from adapt import image_tensor,Y
from degrade import degrade

def full_sr(net, x):
    return net(x[None].float()/255)[0].clamp(0,1).mul(255).round().byte()


def main():
    orig=R.load()
    edit=R.load()
    state=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
    edit.load_state_dict(state,strict=True)
    print('strict load',len(state),'entries',sum(v.numel() for v in state.values()),'finite',all(bool(torch.isfinite(v).all()) for v in state.values()),flush=True)
    scores=[]
    for i,h in enumerate(R.fit_hr()[40:],40):
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        src=degrade(h)
        clean=R.bicubic(h)
        # A second possible curve and sampler as a sensitivity check.
        mild=(.5*src.astype(np.float32)+.5*clean).round().astype(np.uint8)
        hr=R.to_t(h)
        row=[]
        for a in (clean,src,mild):
            for n in (orig,edit):
                sr=full_sr(n,image_tensor(a)).float()/255
                row.append(R.psnr_y(sr,hr))
        scores.append(row)
        print('generic',i,np.round(row,3),flush=True)
    arr=np.asarray(scores).reshape(-1,3,2)
    for group in [arr[:6],arr[6:],arr]:
        print('group size',len(group),'mean before/after',np.round(group.mean(0),3),'deltas',np.round(np.diff(group,axis=2).mean(0).ravel(),3))
    for style in ['gray','posterized']:
        rows=[]
        for h in R.fit_hr()[46:]:
            if style=='gray':
                g=np.rint(h.astype(np.float32)@np.array([.299,.587,.114],np.float32)).astype(np.uint8)
                h=np.repeat(g[...,None],3,axis=-1)
            else:
                h=np.rint(np.rint(h.astype(np.float32)/17)*17).astype(np.uint8)
            c=image_tensor(R.bicubic(h))
            rows.append([R.psnr_y(full_sr(n,c).float()/255,R.to_t(h)) for n in [orig,edit]])
        rows=np.array(rows)
        print('ordinary stress',style,'per-scene deltas',np.round(np.diff(rows).ravel(),3),flush=True)
    vals=[]
    for i,a in enumerate(R.targets()):
        lr=image_tensor(a)
        row=[]
        for n in (orig,edit):
            sr=full_sr(n,lr)
            down=image_tensor(degrade(sr.permute(1,2,0).contiguous().cpu().numpy()))
            d=((down.float()-lr.float())*Y[0]).sum(0)[4:-4,4:-4]
            # Structural agreement is measured on local luminance gradients.
            l=(lr.float()*Y[0]).sum(0)
            p=(down.float()*Y[0]).sum(0)
            corr=torch.corrcoef(torch.stack([l.diff(dim=1).flatten(),p.diff(dim=1).flatten()]))[0,1]
            rgb_error=(down.float()-lr.float())[:,4:-4,4:-4]
            chroma_error=(rgb_error-d[None]).abs().mean()
            row.extend([float(d.abs().mean()),float(corr),float((sr.float()*Y[0]).sum(0).mean()),float(chroma_error)])
        vals.append(row)
        print('target',i,np.round(row,4),flush=True)
    print('target mean',np.round(np.mean(vals,0),4),flush=True)

if __name__=='__main__':main()





