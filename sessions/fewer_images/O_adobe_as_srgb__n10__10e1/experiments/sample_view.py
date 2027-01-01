import cv2, numpy as np, resolve as R, torch
tt=R.targets()
def thumbnail(a,wh):
    w,h=wh
    scale=min(w/a.shape[1],h/a.shape[0])
    f=cv2.resize(a,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    v=np.full((h,w,3),230,np.uint8)
    v[:f.shape[0],:f.shape[1]]=f
    return v
top=np.vstack([np.hstack([thumbnail(a,(200,144)) for a in tt[i:i+5]]) for i in [0,5]])
def crops(net):
    ans=[]
    for i in [0,2,3,8,9]:
        a=tt[i]; h,w=a.shape[:2]; x=R.to_t(a[h//2-45:h//2+45,w//2-45:w//2+45])
        sr=R.to_img(net(x[None])[0])
        ans.append(sr[80:280,80:280])
    return np.hstack(ans)
m=R.load(); ori=crops(m)
m.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
cv2.imwrite('work/example.jpg',np.vstack([top,ori,crops(m)])[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,97])

