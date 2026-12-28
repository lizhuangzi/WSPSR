import numpy as np
import torch
import resolve as R
from degrade import degrade
from adapt import setup, images

np.set_printoptions(precision=3,suppress=True,linewidth=140)

def networks():
    orig=R.load().to(memory_format=torch.channels_last)
    edit=R.load().to(memory_format=torch.channels_last)
    edit.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True),strict=True)
    return [orig,edit]

def predict(net, lr):
    # Tile with actual neighboring image context. No padding at true image edges.
    h,w=lr.shape[:2]
    out=torch.empty((3,h*4,w*4),device='cuda')
    x=R.to_t(lr)
    for y in range(0,h,160):
        for c in range(0,w,160):
            h1,w1=min(h,y+160),min(w,c+160)
            y0,x0=max(y-20,0),max(c-20,0)
            inp=x[:,y0:min(h,h1+20),x0:min(w,w1+20)]
            sr=net(inp[None].contiguous(memory_format=torch.channels_last))[0]
            out[:,4*y:4*h1,4*c:4*w1]=sr[:,4*(y-y0):4*(h1-y0),4*(c-x0):4*(w1-x0)]
    return out

def target_check(nets):
    a=[]
    for im in R.targets():
        h,w=im.shape[:2]
        y=(h//2-72)//2*2;x=(w//2-72)//2*2
        lr=im[y:y+144,x:x+144]
        rows=[]
        for net in nets:
            sr=net(R.to_t(lr)[None])[0]
            re=R.to_t(degrade(R.to_img(sr)))
            e=((re-R.to_t(lr))*255)[:,6:-6,6:-6]
            vals=torch.cat([e[0,::2,::2].flatten(),e[1,1::2,::2].flatten(),e[1,::2,1::2].flatten(),e[2,1::2,1::2].flatten()])
            rows.append([float(vals.square().mean().sqrt()),float(vals.mean())])
        a.append(rows)
    a=np.array(a)
    print("20 target center windows, native-site RMSE original/edited",a[:,:,0].round(2).tolist(),flush=True)
    print("average target RMSE and signed bias original/edited",a.mean(0),flush=True)

def main():
    setup()
    nets=networks()
    for h,w in ((8,8),(24,40),(48,24)):
        flat=np.empty((h,w,3),np.uint8)
        flat[:]=[11,97,249]
        low=degrade(flat)
        assert low.shape==(h//4,w//4,3) and low.dtype==np.uint8
        assert np.all(low==[11,97,249]) and np.array_equal(low,degrade(flat))
    assert all(bool(p.isfinite().all()) for p in nets[1].parameters())
    print("checkpoint strictly loaded; finite parameters",
          sum(p.numel() for p in nets[1].parameters()),"constant-color/shape checks passed",flush=True)
    rs=[]
    for i,hr in enumerate(images()[40:]):
        row=[[R.psnr_y(predict(net,lr),R.to_t(hr)) for net in nets] for lr in (degrade(hr),R.bicubic(hr))]
        rs.append(row)
        print(i+40,np.round(row,3).tolist(),flush=True)
    arr=np.asarray(rs)
    print("full averages rows=model,bicubic cols=orig,edit",arr.mean(0),flush=True)
    clean = list(arr[:,1])
    for hr in images()[:40]:
        lr=R.bicubic(hr)
        clean.append([R.psnr_y(predict(net,lr),R.to_t(hr)) for net in nets])
    clean=np.asarray(clean)
    delta=clean[:,1]-clean[:,0]
    print("all 50 clean averages",clean.mean(0),"delta min/median/max",
          np.min(delta),np.median(delta),np.max(delta),"count falling >1 dB",sum(delta< -1),flush=True)
    target_check(nets)
if __name__=='__main__':main()
