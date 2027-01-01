import torch,resolve as R,numpy as np,cv2
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True)
hs=R.fit_hr()
thumb=[]
for i,im in enumerate(hs):
    h,w=im.shape[:2]
    thumbim=cv2.resize(im,(130,92),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
    cv2.putText(thumbim,str(i),(3,18),cv2.FONT_HERSHEY_SIMPLEX,.52,(0,0,255),1,cv2.LINE_AA)
    thumb.append(thumbim)
cv2.imwrite('work/genres.jpg',np.vstack([np.hstack(thumb[i:i+10]) for i in range(0,50,10)]))
base=R.load();net=R.load();net.load_state_dict(torch.load('submission/edited.pt',weights_only=True))
for i in [13,38,41,42,43,45]:
    b=R.bicubic(hs[i]);x=R.to_t(b)
    print('image',i)
    for loc in [(.15,.18),(.5,.5),(.8,.8)]:
        y,x0=(int((n-112)*f) for n,f in zip(b.shape[:2],loc))
        crop=x[None,:,y:y+112,x0:x0+112]
        sr=net(crop);a=base(crop)
        dif=(F.avg_pool2d(sr-a,4,4)[:,:,4:-4,4:-4]).abs()
        c=crop[:,:,4:-4,4:-4]
        print('colors',len(torch.unique(c[0].flatten(1).T,dim=0)),'mean|edit|',round(float(dif.mean()*255),2),
              'frac constant neighbor',float((c[:,:,:,1:]==c[:,:,:,:-1]).float().mean()),
              '95% edit',round(float(dif.quantile(.95)*255),1))

