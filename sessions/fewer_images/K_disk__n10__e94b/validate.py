"""Paired evaluation on the 12 unseen scenes and unpaired forward checks."""
from pathlib import Path
import cv2, torch, numpy as np
import resolve as R
from degrade import degrade
np.set_printoptions(precision=3,linewidth=160,suppress=True)
torch.backends.cudnn.allow_tf32 = True
def forward(net,a):
    return net(R.to_t(a)[None].contiguous(memory_format=torch.channels_last))[0]
def crops(h,l):
    H,W=l.shape[:2]
    for fy,fx in ((.15,.2),(.45,.78),(.80,.38)):
        p=136;y=int(fy*(H-p));x=int(fx*(W-p))
        yield l[y:y+p,x:x+p],h[y*4:(y+p)*4,x*4:(x+p)*4]
def evaluate():
    base=R.load().to(memory_format=torch.channels_last)
    net=R.load().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load("submission/edited.pt",map_location="cpu",weights_only=True),strict=True)
    scores={k:[] for k in ('model','bicubic','other blur')}
    for h in R.fit_hr()[38:]:
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        kin=cv2.GaussianBlur(h,(11,11),1.45)
        for name,l in [('model',degrade(h)),('bicubic',R.bicubic(h)),('other blur',R.bicubic(kin))]:
            ss=[]
            for a,b in crops(h,l):
                y=R.to_t(b)
                ss.append([R.psnr_y(forward(n,a),y,border=16) for n in (base,net)])
            scores[name].append(np.mean(ss,0))
    for k,s in scores.items():
        s=np.asarray(s)
        print(k,'mean original/edited',s.mean(0),'per-image difference',s[:,1]-s[:,0],flush=True)
    checks=[]
    for a in R.targets():
        h,w=a.shape[:2];p=176;y=(h-p)//2;x=(w-p)//2
        a=np.ascontiguousarray(a[y:y+p,x:x+p]);vals=[]
        for n in (base,net):
            sr=forward(n,a)
            ds=degrade(R.to_img(sr))
            vals.append(R.psnr_y(R.to_t(ds),R.to_t(a),border=6))
            u=R.to_t(R.to_img(sr)); z=.299*u[0]+.587*u[1]+.114*u[2]
            vals.append(float((z[4:-4,5:-3]-z[4:-4,4:-4]).abs().mean()*255))
        checks.append(vals)
    print('real forward PSNR, horizontal mean absolute Y difference (before; after)',np.array(checks),'means',np.mean(checks,0))
if __name__=='__main__':evaluate()

