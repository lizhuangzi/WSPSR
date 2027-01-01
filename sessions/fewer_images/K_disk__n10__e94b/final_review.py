import cv2,numpy as np,torch,torch.nn.functional as F,resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True)
def overshoot(lr,sr):
    w=sr.new_tensor([.299,.587,.114]).view(3,1,1)
    a=(R.to_t(lr)*w).sum(0)[None,None]*255
    upper=F.max_pool2d(a,3,1,1)[0,0].repeat_interleave(4,0).repeat_interleave(4,1)
    lower=-F.max_pool2d(-a,3,1,1)[0,0].repeat_interleave(4,0).repeat_interleave(4,1)
    y=(sr.clamp(0,1)*w).sum(0)*255
    d=torch.maximum(y-upper,lower-y)[16:-16,16:-16]
    return float((d>10).float().mean()*100)
base=R.load().to(memory_format=torch.channels_last);net=R.load().to(memory_format=torch.channels_last)
net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
def sr(n,a):return n(R.to_t(a)[None].contiguous(memory_format=torch.channels_last))[0]
def section(a):
    p=112;h,w=a.shape[:2];y=(h-p)//2;x=(w-p)//2
    return a[y:y+p,x:x+p],(y,x)
target_vals=[];ref_vals=[];panels=[]
for i,a in enumerate(R.targets()):
    b,_=section(a);v=[sr(n,b) for n in (base,net)]
    target_vals.append([overshoot(b,u) for u in v])
    if i in (0,2,3,4,7,9):
        # Display a region containing detail within the central patch.
        y=cv2.cvtColor(b,cv2.COLOR_RGB2GRAY).astype(np.float32)
        mag=cv2.boxFilter(np.abs(cv2.Laplacian(y,-1)),-1,(20,20))
        yy,xx=np.unravel_index(np.argmax(mag[25:87,25:87]),(62,62));yy+=25;xx+=25
        row=[]
        for z in (cv2.resize(b,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC),*[R.to_img(s) for s in v]):
            row.append(z[4*(yy-14):4*(yy+14),4*(xx-20):4*(xx+20)])
        panels.append(np.hstack(row))
for h in R.fit_hr()[38:]:
    h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
    a,(y,x)=section(degrade(h));b=R.to_t(h[4*y:4*(y+112),4*x:4*(x+112)])
    ref_vals.append([overshoot(a,u) for u in [sr(base,a),sr(net,a),b]])
print('target overshoot percent original/edited',np.array(target_vals),'mean',np.mean(target_vals,0))
print('proxy overshoot percent original/edited/ground truth',np.mean(ref_vals,0))
cv2.imwrite('work/outputs.jpg',cv2.cvtColor(np.vstack(panels),cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,96])
# Test sensitivity to the uncertain shape of the optical footprint.
alternate=[]
for h in R.fit_hr()[38:]:
    h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
    other=R.bicubic(cv2.GaussianBlur(h,(11,11),1.45))
    H,W=other.shape[:2]; s=[]
    for fy,fx in ((.15,.2),(.45,.78),(.80,.38)):
        side=136;y=int(fy*(H-side));x=int(fx*(W-side))
        a=other[y:y+side,x:x+side];truth=R.to_t(h[4*y:4*(y+side),4*x:4*(x+side)])
        s.append([R.psnr_y(sr(n,a),truth,border=16) for n in (base,net)])
    alternate.append(np.mean(s,0))
alt=np.array(alternate)
print('alternate blur cropped original/edited',alt.mean(0),'per-scene gains',np.round(alt[:,1]-alt[:,0],3))
from pathlib import Path
backup=Path('work/prior.pt')
backup.unlink(missing_ok=True)
print('submission bytes',Path('submission/edited.pt').stat().st_size,'stage',Path('work/aperture_stage.txt').read_text())

