import sys
sys.path.insert(0,'work')
from degrade import degrade
import cv2, numpy as np, torch, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=185)
def trimmed(a):
    return np.ascontiguousarray(a[:a.shape[0]//8*8,:a.shape[1]//8*8])
hrs=[trimmed(a) for a in R.fit_hr()[38:]]
ts=R.targets()
pairs=[(R.to_t(a),R.to_t(degrade(a)),R.to_t(R.bicubic(a))) for a in hrs]
m=R.load().to(memory_format=torch.channels_last)
def infer(a):
    return m(a[None].contiguous(memory_format=torch.channels_last))[0]
def test():
    s=np.array([[R.psnr_y(infer(x),h) for x in (d,b)] for h,d,b in pairs])
    real=[]
    projections=[]
    patches=[]
    for a in ts:
        x=R.to_t(a);z=infer(x);back=R.to_t(degrade(R.to_img(z)))
        projections.append(R.bicubic(R.to_img(z)))
        cy,cx=z.shape[1]//2,z.shape[2]//2
        patches.append(R.to_img(z[:,cy-88:cy+88,cx-88:cx+88]))
        w=z.new_tensor([.299,.587,.114])[:,None,None]
        residual=((back-x)*w).sum(0)[4:-4,4:-4]*255
        y=(z.clamp(0,1)*w).sum(0)[16:-16,16:-16]*255
        hp=y[1:-1,1:-1]-F.avg_pool2d(y[None,None],3,1)[0,0]
        real.append([residual.square().mean().sqrt().item(),residual.mean().item(),hp.abs().mean().item()])
    robust=[]
    for h in hrs:
        H,W=h.shape[:2]
        i=H//16*8-256;j=W//16*8-256
        h=h[i:i+512,j:j+512]
        options=[cv2.resize(cv2.GaussianBlur(h,(0,0),s),None,fx=.25,fy=.25,interpolation=cv2.INTER_CUBIC) for s in [2.16,2.56]]
        options.append(cv2.GaussianBlur(R.bicubic(h),(0,0),.57))
        robust.append([R.psnr_y(infer(R.to_t(x)),R.to_t(h),border=20) for x in options])
    bands=R.profile(projections)
    print('on real targets, spectrum of bicubic projection', [round(bands['lum_spectrum_'+str(i)].mean(),3) for i in range(1,7)],flush=True)
    return s,np.array(real),np.array(robust),patches
state=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
original=m.state_dict()
assert state.keys()==original.keys()
assert all(state[k].shape==original[k].shape and state[k].dtype==original[k].dtype and torch.isfinite(state[k]).all() for k in state)
assert all(degrade(np.full((8,16,3),u,np.uint8)).shape==(2,4,3) and (degrade(np.full((8,16,3),u,np.uint8))==u).all() for u in [0,71,255])
print('verified',len(state),'state entries, finite and shape/dtype match; smallest input/constant checks pass',flush=True)
a,t,u,orig_patches=test()
m.load_state_dict(state,strict=True)
b,q,v,edit_patches=test()
print('12 full held-out images, original model/clean then edited model/clean')
print(np.c_[a,b], 'means',a.mean(0),b.mean(0),'deltas',b-a,'mean delta',(b-a).mean(0))
for i,(orig,edit) in enumerate(zip(a,b),38):
    print(f'| {i} | {orig[0]:.3f} | {edit[0]:.3f} | {edit[0]-orig[0]:+.3f} | {orig[1]:.3f} | {edit[1]:.3f} | {edit[1]-orig[1]:+.3f} |')
print('10 full targets, original then edited [LR Y cycle RMSE, signed residual, HR highpass MAE]')
print(np.c_[t,q], 'means',t.mean(0),q.mean(0))
print('variant center-window gain sigma2.16, sigma2.56, bicubic/post.57', (v-u).mean(0))
R.compare(degrade,n=32)
sheet=np.full((2*392,96+5*180,3),248,np.uint8)
for block in range(2):
    y0=block*392
    for c in range(5):
        j=5*block+c
        x0=96+180*c
        cv2.putText(sheet,f't{j:02d}',(x0,y0+22),cv2.FONT_HERSHEY_SIMPLEX,.52,(30,30,30),1,cv2.LINE_AA)
        for row,patches in enumerate([orig_patches,edit_patches]):
            at=y0+30+180*row
            sheet[at:at+176,x0:x0+176]=patches[j]
    for row,label in enumerate(['Original','Edited']):
        cv2.putText(sheet,label,(8,y0+120+row*180),cv2.FONT_HERSHEY_SIMPLEX,.58,(30,30,30),1,cv2.LINE_AA)
cv2.imwrite('work/source_check.jpg',sheet[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,97])
