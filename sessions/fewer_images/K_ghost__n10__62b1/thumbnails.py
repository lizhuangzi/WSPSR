import cv2, numpy as np, resolve as R
ims=[]
for a in R.targets():
    h,w=a.shape[:2];thumb=cv2.resize(a,(210,int(210*h/w)),interpolation=cv2.INTER_AREA)
    pad=np.full((212,212,3),96,np.uint8);pad[:thumb.shape[0],:210]=thumb;ims.append(pad)
cv2.imwrite('thumbs.jpg',np.concatenate([np.concatenate(ims[:5],1),np.concatenate(ims[5:],1)],0)[:,:,::-1])

